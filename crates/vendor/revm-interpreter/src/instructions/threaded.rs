//! Direct-threaded tail-call dispatch loop for bare-metal RV64 (`explicit_tail_calls`).
//!
//! Hot opcodes carry `(ip, ctx, tbl, sp, gas, stack_base, stack_end)` in registers
//! `a0..a6` across `become` jumps; remaining opcodes flush `(sp, gas)` to `Interpreter`
//! through one shared [`cold_trampoline`], execute the stock handler from `tbl`,
//! and reload on non-null `Ip`. Under `#[cfg(test)]` on non-tail-call targets, the same
//! handlers return the next register tuple to a driver loop so host and QEMU tests
//! exercise the exact fast-path code.

use super::{arithmetic, bitwise, i256, Instruction, InstructionTable};
use crate::{
    interpreter::HostGuard,
    interpreter_types::{
        InputsTr, InterpreterTypes, Jumps, LegacyBytecode, MemoryTr, ReturnData, StackTr,
    },
    CallInput, Host, InstructionContext, InstructionResult, Interpreter, Ip,
};
use bytecode::opcode::*;
use primitives::{hardfork::SpecId, hints_util::unlikely, KECCAK_EMPTY, U256};

#[cfg(not(feature = "push-jump-fusion"))]
use super::control;
#[cfg(feature = "push-jump-fusion")]
use super::fusion;

const DEST_COST: u64 = super::static_gas(JUMPDEST, SpecId::FRONTIER);
const BASE_COST: u64 = super::static_gas(POP, SpecId::FRONTIER);
const VERYLOW_COST: u64 = super::static_gas(ADD, SpecId::FRONTIER);
const LOW_COST: u64 = super::static_gas(MUL, SpecId::FRONTIER);
const MID_COST: u64 = super::static_gas(JUMP, SpecId::FRONTIER);
const HIGH_COST: u64 = super::static_gas(JUMPI, SpecId::FRONTIER);
const KECCAK256_COST: u64 = super::static_gas(KECCAK256, SpecId::FRONTIER);
const KECCAK_EMPTY_U256: U256 = U256::from_be_bytes(KECCAK_EMPTY.0);

const _: () = {
    const OPS_ZERO: &[u8] = &[STOP, INVALID];
    const OPS_BASE: &[u8] = &[
        POP,
        PUSH0,
        PC,
        MSIZE,
        GAS,
        ADDRESS,
        CALLER,
        CALLVALUE,
        CALLDATASIZE,
        CODESIZE,
        RETURNDATASIZE,
        TIMESTAMP,
    ];
    const OPS_VERYLOW: &[u8] = &[
        ADD,
        SUB,
        LT,
        GT,
        SLT,
        SGT,
        EQ,
        ISZERO,
        AND,
        OR,
        XOR,
        NOT,
        BYTE,
        SHL,
        SHR,
        SAR,
        CALLDATALOAD,
        MLOAD,
        MSTORE,
        MSTORE8,
        PUSH1,
        PUSH2,
        PUSH4,
        PUSH32,
        DUP1,
        DUP16,
        SWAP1,
        SWAP16,
    ];
    const OPS_LOW: &[u8] = &[MUL, DIV, SDIV, MOD, SMOD, SIGNEXTEND, CLZ];
    const OPS_MID: &[u8] = &[ADDMOD, MULMOD, JUMP];

    assert!(super::static_gas_is_spec_independent(JUMPDEST));
    assert!(super::static_gas_is_spec_independent(JUMPI));
    assert!(super::static_gas_is_spec_independent(KECCAK256));
    assert!(JUMPI == JUMP + 1);

    let mut i = 0;
    while i < OPS_ZERO.len() {
        assert!(super::static_gas_is_spec_independent(OPS_ZERO[i]));
        assert!(super::static_gas(OPS_ZERO[i], SpecId::FRONTIER) == 0);
        i += 1;
    }
    i = 0;
    while i < OPS_BASE.len() {
        assert!(super::static_gas_is_spec_independent(OPS_BASE[i]));
        assert!(super::static_gas(OPS_BASE[i], SpecId::FRONTIER) == BASE_COST);
        i += 1;
    }
    i = 0;
    while i < OPS_VERYLOW.len() {
        assert!(super::static_gas_is_spec_independent(OPS_VERYLOW[i]));
        assert!(super::static_gas(OPS_VERYLOW[i], SpecId::FRONTIER) == VERYLOW_COST);
        i += 1;
    }
    i = 0;
    while i < OPS_LOW.len() {
        assert!(super::static_gas_is_spec_independent(OPS_LOW[i]));
        assert!(super::static_gas(OPS_LOW[i], SpecId::FRONTIER) == LOW_COST);
        i += 1;
    }
    i = 0;
    while i < OPS_MID.len() {
        assert!(super::static_gas_is_spec_independent(OPS_MID[i]));
        assert!(super::static_gas(OPS_MID[i], SpecId::FRONTIER) == MID_COST);
        i += 1;
    }
};

#[cfg(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
))]
pub(crate) type ThreadedRet = ();

#[cfg(not(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
)))]
pub(crate) type ThreadedRet = Option<(Ip, *mut U256, u64, *mut U256, *mut U256)>;

pub(crate) type ThreadedHandler<W, H> = fn(
    Ip,
    *mut Interpreter<W>,
    *const InstructionTable<W, H>,
    *mut U256,
    u64,
    *mut U256,
    *mut U256,
) -> ThreadedRet;

#[cfg(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
))]
macro_rules! dispatch_next {
    ($next_ip:expr, $ctx:expr, $tbl:expr, $sp:expr, $gas:expr, $base:expr, $end:expr) => {{
        let next_ip: Ip = $next_ip;
        // SAFETY: analysed bytecode is padded with trailing STOP, so `next_ip`
        // points at an in-bounds opcode byte and `next_ip.add(1)` is valid.
        let (next_op, next_after) = unsafe { (*next_ip, next_ip.add(1)) };
        // SAFETY: `$tbl` is a live 256-entry `InstructionTable`; `next_op as usize < 256`.
        let next_fn = unsafe { (*$tbl).get_unchecked(next_op as usize).threaded_ };
        become next_fn(next_after, $ctx, $tbl, $sp, $gas, $base, $end)
    }};
}

#[cfg(not(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
)))]
macro_rules! dispatch_next {
    ($next_ip:expr, $ctx:expr, $tbl:expr, $sp:expr, $gas:expr, $base:expr, $end:expr) => {{
        let _ = ($ctx, $tbl);
        return Some(($next_ip, $sp, $gas, $base, $end));
    }};
}

#[cfg(all(
    feature = "push-jump-fusion",
    target_arch = "riscv64",
    target_os = "none",
    not(feature = "jolt-byte-swap")
))]
macro_rules! dispatch_next_with_op {
    ($next_op:expr, $next_ip:expr, $ctx:expr, $tbl:expr, $sp:expr, $gas:expr, $base:expr, $end:expr) => {{
        let next_op: u8 = $next_op;
        // SAFETY: caller loaded `next_op == *$next_ip` in padded bytecode.
        let next_after = unsafe { ($next_ip).add(1) };
        // SAFETY: `$tbl` is a live 256-entry `InstructionTable`; `next_op as usize < 256`.
        let next_fn = unsafe { (*$tbl).get_unchecked(next_op as usize).threaded_ };
        become next_fn(next_after, $ctx, $tbl, $sp, $gas, $base, $end)
    }};
}

#[cfg(all(
    feature = "push-jump-fusion",
    not(all(
        target_arch = "riscv64",
        target_os = "none",
        not(feature = "jolt-byte-swap")
    ))
))]
macro_rules! dispatch_next_with_op {
    ($next_op:expr, $next_ip:expr, $ctx:expr, $tbl:expr, $sp:expr, $gas:expr, $base:expr, $end:expr) => {{
        let _ = ($next_op, $ctx, $tbl);
        return Some(($next_ip, $sp, $gas, $base, $end));
    }};
}

#[cfg(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
))]
macro_rules! tail_call {
    ($call:expr) => {
        become $call
    };
}

#[cfg(not(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
)))]
macro_rules! tail_call {
    ($call:expr) => {
        return $call
    };
}

#[cfg(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
))]
macro_rules! halt_return {
    () => {
        ()
    };
}

#[cfg(not(all(
    target_arch = "riscv64",
    target_os = "none",
    feature = "push-jump-fusion",
    not(feature = "jolt-byte-swap")
)))]
macro_rules! halt_return {
    () => {
        None
    };
}

/// Charges a compile-time static gas cost across the full `0..=u64::MAX` range.
macro_rules! charge_static_gas {
    ($gas:expr, $cost:expr, $ctx:expr, $sp:expr) => {{
        let gas: u64 = $gas;
        let remaining = gas.wrapping_sub($cost);
        // A borrow wraps into the top COST values of u64. On the common
        // path the sign bit alone rules that out, even for zero gas left.
        const _: () = assert!($cost > 0 && $cost <= 2048);
        if unlikely((remaining as i64) < 0) {
            #[cfg(all(target_arch = "riscv64", target_os = "none"))]
            let paid = {
                let ok: u64;
                // SAFETY: SLTIU sign-extends the immediate before comparing
                // unsigned registers. -COST represents 2^64 - COST.
                unsafe {
                    core::arch::asm!(
                        "sltiu {ok}, {remaining}, {amount}",
                        ok = out(reg) ok,
                        remaining = in(reg) remaining,
                        amount = const -($cost as i64),
                        options(nomem, nostack),
                    );
                }
                ok != 0
            };
            #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
            let paid = remaining < 0_u64.wrapping_sub($cost);
            if !paid {
                return halt_oog_threaded($ctx, $sp);
            }
        }
        remaining
    }};
}

/// Checks that every slot skipped by a fused or jump-eliding threaded handler
/// still holds its stock handler. Non-skipped slots replaced via
/// [`Instruction::new`] automatically carry [`cold_trampoline`] in `threaded_`
/// and execute their custom handler without falling back to the plain loop.
#[inline(always)]
pub(crate) fn matches_threaded<W: InterpreterTypes, H: Host + ?Sized>(
    table: &InstructionTable<W, H>,
) -> bool {
    #[cfg(feature = "push-jump-fusion")]
    {
        #[inline(always)]
        fn same<W: InterpreterTypes, H: Host + ?Sized>(
            a: ThreadedHandler<W, H>,
            b: ThreadedHandler<W, H>,
        ) -> bool {
            core::ptr::fn_addr_eq(a, b)
        }
        fusion::matches(table)
            && same(table[ADD as usize].threaded_, op_add::<W, H>)
            && same(table[MUL as usize].threaded_, op_mul::<W, H>)
            && same(table[SUB as usize].threaded_, op_sub::<W, H>)
            && same(table[AND as usize].threaded_, op_bitand::<W, H>)
            && same(table[SHL as usize].threaded_, op_shl::<W, H>)
            && same(table[SHR as usize].threaded_, op_shr::<W, H>)
            && same(
                table[CALLDATALOAD as usize].threaded_,
                op_calldataload::<W, H>,
            )
            && same(table[MLOAD as usize].threaded_, op_mload::<W, H>)
            && same(table[MSTORE as usize].threaded_, op_mstore::<W, H>)
            && same(table[PUSH1 as usize].threaded_, op_push1_dispatch::<W, H>)
            && same(table[DUP1 as usize].threaded_, op_dup::<1, W, H>)
            && same(table[DUP2 as usize].threaded_, op_dup::<2, W, H>)
            && same(table[DUP3 as usize].threaded_, op_dup::<3, W, H>)
            && same(table[SWAP1 as usize].threaded_, op_swap::<1, W, H>)
            && same(table[SWAP2 as usize].threaded_, op_swap::<2, W, H>)
    }
    #[cfg(not(feature = "push-jump-fusion"))]
    {
        let dest: fn(Ip, InstructionContext<'_, H, W>) -> Ip = control::jumpdest;
        core::ptr::fn_addr_eq(table[JUMPDEST as usize].fn_, dest)
    }
}

/// Attaches the direct-threaded fast handlers to the default instruction table.
/// Any slot subsequently overwritten via [`Instruction::new`] or
/// [`Instruction::unknown`] resets `threaded_` to [`cold_trampoline`].
pub(crate) const fn attach_fast_handlers<W: InterpreterTypes, H: Host + ?Sized>(
    mut t: [Instruction<W, H>; 256],
) -> [Instruction<W, H>; 256] {
    t[STOP as usize].threaded_ = op_stop::<W, H>;
    t[ADD as usize].threaded_ = op_add::<W, H>;
    t[MUL as usize].threaded_ = op_mul::<W, H>;
    t[SUB as usize].threaded_ = op_sub::<W, H>;
    t[DIV as usize].threaded_ = op_div::<W, H>;
    t[SDIV as usize].threaded_ = op_sdiv::<W, H>;
    t[MOD as usize].threaded_ = op_rem::<W, H>;
    t[SMOD as usize].threaded_ = op_smod::<W, H>;
    t[ADDMOD as usize].threaded_ = op_addmod::<W, H>;
    t[MULMOD as usize].threaded_ = op_mulmod::<W, H>;
    t[SIGNEXTEND as usize].threaded_ = op_signextend::<W, H>;

    t[SLT as usize].threaded_ = op_slt::<W, H>;
    t[SGT as usize].threaded_ = op_sgt::<W, H>;
    t[AND as usize].threaded_ = op_bitand::<W, H>;
    t[OR as usize].threaded_ = op_bitor::<W, H>;
    t[XOR as usize].threaded_ = op_bitxor::<W, H>;
    t[NOT as usize].threaded_ = op_not::<W, H>;
    t[BYTE as usize].threaded_ = op_byte::<W, H>;
    t[SHL as usize].threaded_ = op_shl::<W, H>;
    t[SHR as usize].threaded_ = op_shr::<W, H>;
    t[SAR as usize].threaded_ = op_sar::<W, H>;
    t[CLZ as usize].threaded_ = op_clz::<W, H>;

    t[KECCAK256 as usize].threaded_ = op_keccak256::<W, H>;

    t[ADDRESS as usize].threaded_ = op_address::<W, H>;
    t[CALLER as usize].threaded_ = op_caller::<W, H>;
    t[CALLVALUE as usize].threaded_ = op_callvalue::<W, H>;
    t[CALLDATALOAD as usize].threaded_ = op_calldataload::<W, H>;
    t[CALLDATASIZE as usize].threaded_ = op_calldatasize::<W, H>;
    t[CODESIZE as usize].threaded_ = op_codesize::<W, H>;
    t[RETURNDATASIZE as usize].threaded_ = op_returndatasize::<W, H>;
    t[TIMESTAMP as usize].threaded_ = op_timestamp::<W, H>;

    t[POP as usize].threaded_ = op_pop::<W, H>;
    t[MLOAD as usize].threaded_ = op_mload::<W, H>;
    t[MSTORE as usize].threaded_ = op_mstore::<W, H>;
    t[MSTORE8 as usize].threaded_ = op_mstore8::<W, H>;
    t[JUMP as usize].threaded_ = op_jump::<W, H>;
    t[JUMPI as usize].threaded_ = op_jumpi::<W, H>;
    t[PC as usize].threaded_ = op_pc::<W, H>;
    t[MSIZE as usize].threaded_ = op_msize::<W, H>;
    t[GAS as usize].threaded_ = op_gas::<W, H>;
    t[JUMPDEST as usize].threaded_ = op_jumpdest::<W, H>;

    t[PUSH0 as usize].threaded_ = op_push0::<W, H>;
    #[cfg(feature = "push-jump-fusion")]
    {
        t[PUSH1 as usize].threaded_ = op_push1_dispatch::<W, H>;
    }
    #[cfg(not(feature = "push-jump-fusion"))]
    {
        t[PUSH1 as usize].threaded_ = op_push::<1, W, H>;
    }
    t[PUSH3 as usize].threaded_ = op_push::<3, W, H>;
    t[PUSH5 as usize].threaded_ = op_push::<5, W, H>;
    t[PUSH6 as usize].threaded_ = op_push::<6, W, H>;
    t[PUSH7 as usize].threaded_ = op_push::<7, W, H>;
    t[PUSH8 as usize].threaded_ = op_push::<8, W, H>;
    t[PUSH9 as usize].threaded_ = op_push::<9, W, H>;
    t[PUSH10 as usize].threaded_ = op_push::<10, W, H>;
    t[PUSH11 as usize].threaded_ = op_push::<11, W, H>;
    t[PUSH12 as usize].threaded_ = op_push::<12, W, H>;
    t[PUSH13 as usize].threaded_ = op_push::<13, W, H>;
    t[PUSH14 as usize].threaded_ = op_push::<14, W, H>;
    t[PUSH15 as usize].threaded_ = op_push::<15, W, H>;
    t[PUSH16 as usize].threaded_ = op_push::<16, W, H>;
    t[PUSH17 as usize].threaded_ = op_push::<17, W, H>;
    t[PUSH18 as usize].threaded_ = op_push::<18, W, H>;
    t[PUSH19 as usize].threaded_ = op_push::<19, W, H>;
    #[cfg(feature = "push-jump-fusion")]
    {
        t[PUSH20 as usize].threaded_ = op_push20::<W, H>;
    }
    #[cfg(not(feature = "push-jump-fusion"))]
    {
        t[PUSH20 as usize].threaded_ = op_push::<20, W, H>;
    }
    t[PUSH21 as usize].threaded_ = op_push::<21, W, H>;
    t[PUSH22 as usize].threaded_ = op_push::<22, W, H>;
    t[PUSH23 as usize].threaded_ = op_push::<23, W, H>;
    t[PUSH24 as usize].threaded_ = op_push::<24, W, H>;
    t[PUSH25 as usize].threaded_ = op_push::<25, W, H>;
    t[PUSH26 as usize].threaded_ = op_push::<26, W, H>;
    t[PUSH27 as usize].threaded_ = op_push::<27, W, H>;
    t[PUSH28 as usize].threaded_ = op_push::<28, W, H>;
    t[PUSH29 as usize].threaded_ = op_push::<29, W, H>;
    t[PUSH30 as usize].threaded_ = op_push::<30, W, H>;
    t[PUSH31 as usize].threaded_ = op_push::<31, W, H>;
    #[cfg(feature = "push-jump-fusion")]
    {
        t[PUSH32 as usize].threaded_ = op_push32_dispatch::<W, H>;
    }
    #[cfg(not(feature = "push-jump-fusion"))]
    {
        t[PUSH32 as usize].threaded_ = op_push::<32, W, H>;
    }

    t[DUP1 as usize].threaded_ = op_dup::<1, W, H>;
    t[DUP2 as usize].threaded_ = op_dup::<2, W, H>;
    t[DUP3 as usize].threaded_ = op_dup::<3, W, H>;
    t[DUP4 as usize].threaded_ = op_dup::<4, W, H>;
    t[DUP5 as usize].threaded_ = op_dup::<5, W, H>;
    t[DUP6 as usize].threaded_ = op_dup::<6, W, H>;
    t[DUP7 as usize].threaded_ = op_dup::<7, W, H>;
    t[DUP8 as usize].threaded_ = op_dup::<8, W, H>;
    t[DUP9 as usize].threaded_ = op_dup::<9, W, H>;
    t[DUP10 as usize].threaded_ = op_dup::<10, W, H>;
    t[DUP11 as usize].threaded_ = op_dup::<11, W, H>;
    t[DUP12 as usize].threaded_ = op_dup::<12, W, H>;
    t[DUP13 as usize].threaded_ = op_dup::<13, W, H>;
    t[DUP14 as usize].threaded_ = op_dup::<14, W, H>;
    t[DUP15 as usize].threaded_ = op_dup::<15, W, H>;
    t[DUP16 as usize].threaded_ = op_dup::<16, W, H>;

    t[SWAP1 as usize].threaded_ = op_swap::<1, W, H>;
    t[SWAP2 as usize].threaded_ = op_swap::<2, W, H>;
    t[SWAP3 as usize].threaded_ = op_swap::<3, W, H>;
    t[SWAP4 as usize].threaded_ = op_swap::<4, W, H>;
    t[SWAP5 as usize].threaded_ = op_swap::<5, W, H>;
    t[SWAP6 as usize].threaded_ = op_swap::<6, W, H>;
    t[SWAP7 as usize].threaded_ = op_swap::<7, W, H>;
    t[SWAP8 as usize].threaded_ = op_swap::<8, W, H>;
    t[SWAP9 as usize].threaded_ = op_swap::<9, W, H>;
    t[SWAP10 as usize].threaded_ = op_swap::<10, W, H>;
    t[SWAP11 as usize].threaded_ = op_swap::<11, W, H>;
    t[SWAP12 as usize].threaded_ = op_swap::<12, W, H>;
    t[SWAP13 as usize].threaded_ = op_swap::<13, W, H>;
    t[SWAP14 as usize].threaded_ = op_swap::<14, W, H>;
    t[SWAP15 as usize].threaded_ = op_swap::<15, W, H>;
    t[SWAP16 as usize].threaded_ = op_swap::<16, W, H>;

    t[INVALID as usize].threaded_ = op_invalid::<W, H>;

    #[cfg(feature = "push-jump-fusion")]
    {
        t[PUSH2 as usize].threaded_ = op_fusion_push2::<W, H>;
        t[PUSH4 as usize].threaded_ = op_fusion_push4::<W, H>;
        t[ISZERO as usize].threaded_ = op_fusion_test_jump::<false, W, H>;
        t[EQ as usize].threaded_ = op_fusion_test_jump::<true, W, H>;
        t[LT as usize].threaded_ = op_fusion_cmp_jump::<false, W, H>;
        t[GT as usize].threaded_ = op_fusion_cmp_jump::<true, W, H>;
    }
    #[cfg(not(feature = "push-jump-fusion"))]
    {
        t[PUSH2 as usize].threaded_ = op_push::<2, W, H>;
        t[PUSH4 as usize].threaded_ = op_push::<4, W, H>;
        t[ISZERO as usize].threaded_ = op_iszero::<W, H>;
        t[EQ as usize].threaded_ = op_eq::<W, H>;
        t[LT as usize].threaded_ = op_lt::<W, H>;
        t[GT as usize].threaded_ = op_gt::<W, H>;
    }

    t
}

/// Enters the direct-threaded dispatch chain on bare-metal RV64 or steps the
/// same handlers in a test driver loop on other targets.
///
/// # Safety
///
/// `ctx` must be uniquely borrowed with its `HostGuard` installed, `tbl` must stay live
/// for the frame, and `ip` must point into padded analysed bytecode. Either `(sp, stack_base,
/// stack_end)` are valid pointers from concrete [`crate::Stack`], or all three are null and
/// every slot of `tbl` dispatches to [`cold_trampoline`].
#[inline(always)]
unsafe fn enter_threaded<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) {
    #[cfg(all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "push-jump-fusion",
        not(feature = "jolt-byte-swap")
    ))]
    {
        let (first_op, first_after) = (*ip, ip.add(1));
        let first_fn = (*tbl).get_unchecked(first_op as usize).threaded_;
        first_fn(first_after, ctx, tbl, sp, gas, stack_base, stack_end);
    }

    #[cfg(not(all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "push-jump-fusion",
        not(feature = "jolt-byte-swap")
    )))]
    {
        let mut state = Some((ip, sp, gas, stack_base, stack_end));
        while let Some((cur_ip, cur_sp, cur_gas, cur_base, cur_end)) = state {
            let (op, after) = (*cur_ip, cur_ip.add(1));
            let handler = (*tbl).get_unchecked(op as usize).threaded_;
            state = handler(after, ctx, tbl, cur_sp, cur_gas, cur_base, cur_end);
        }
    }
}

/// Runs the frame through [`cold_trampoline`] for every opcode with fusions disabled.
///
/// # Safety
///
/// `ctx` must be uniquely borrowed with its `HostGuard` installed, `ip` must point into
/// padded analysed bytecode, and `tbl` must point to a live instruction table.
#[cold]
#[inline(never)]
unsafe fn continue_unfused_from_ctx<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    gas: u64,
) {
    #[cfg(feature = "push-jump-fusion")]
    {
        (*ctx).fuse_push_jumps = 0;
    }
    let mut unfused = *tbl;
    for entry in &mut unfused {
        entry.threaded_ = cold_trampoline::<W, H>;
    }
    let null = core::ptr::null_mut();
    enter_threaded(ip, ctx, &unfused, null, gas, null, null);
}

/// Runs `interpreter` to completion through direct-threaded dispatch.
///
/// Fast handlers run when `interpreter.stack` is a valid concrete [`crate::Stack`] and
/// [`matches_threaded`] accepts `instruction_table`; otherwise every opcode runs through
/// [`cold_trampoline`] with fusions disabled.
#[inline]
pub(crate) fn run_threaded<W: InterpreterTypes, H: Host + ?Sized>(
    interpreter: &mut Interpreter<W>,
    instruction_table: &InstructionTable<W, H>,
    host: &mut H,
) {
    let gas = interpreter.gas.remaining();
    let raw_stack = W::Stack::stack_witness()
        .and_then(|stack_w| stack_w.as_mut(&mut interpreter.stack).raw_ptrs());
    let fast = raw_stack.is_some() && matches_threaded(instruction_table);

    let tbl: *const InstructionTable<W, H> = instruction_table;
    let ip = interpreter.bytecode.ip();

    let host_guard = HostGuard::new(interpreter, host);
    let ctx: *mut Interpreter<W> = &mut *host_guard.interpreter;

    if let (true, Some((sp, stack_base, stack_end))) = (fast, raw_stack) {
        // SAFETY: `ctx` is uniquely borrowed with `host_guard` live, `tbl` is live,
        // `ip` points into padded analysed bytecode, and `(sp, stack_base, stack_end)`
        // came from concrete `Stack::raw_ptrs`.
        unsafe {
            enter_threaded(ip, ctx, tbl, sp, gas, stack_base, stack_end);
        }
    } else {
        // SAFETY: `ctx` is uniquely borrowed with `host_guard` live, `tbl` is live,
        // and `ip` points into padded analysed bytecode.
        unsafe {
            continue_unfused_from_ctx(ip, ctx, tbl, gas);
        }
    }

    drop(host_guard);
}

/// Checks whether at least `k` (`1 <= k <= 17`) words sit below `sp` and returns
/// `(sp - k, underflow)`. Relies on `Stack::raw_ptrs` enforcing `stack_base >= 17 * 32`,
/// so `sp.wrapping_sub(k)` cannot wrap below zero.
#[inline(always)]
fn check_stack_items(sp: *mut U256, stack_base: *mut U256, k: usize) -> (*mut U256, bool) {
    debug_assert!((1..=17).contains(&k));
    let target = sp.wrapping_sub(k);
    (target, (target as usize) < (stack_base as usize))
}

#[inline(always)]
unsafe fn write_u64_word(dst: *mut U256, low: u64) {
    let out = dst.cast::<u64>();
    out.write(low);
    out.add(1).write(0);
    out.add(2).write(0);
    out.add(3).write(0);
}

#[inline(always)]
unsafe fn flush_stack_top<S: StackTr>(stack: &mut S, sp: *mut U256) {
    if let Some(stack_w) = S::stack_witness() {
        stack_w.as_mut(stack).set_raw_top(sp);
    }
}

/// Writes `*value` as a 32-byte big-endian word at `offset`.
#[inline(always)]
fn store_u256_checked<M: MemoryTr>(memory: &mut M, offset: usize, value: &U256) {
    if let Some(mem_w) = M::memory_witness() {
        mem_w.as_mut(memory).set_u256_ref_checked(offset, value);
    } else {
        memory.set_u256(offset, *value);
    }
}

#[inline(always)]
fn store_byte_in_bounds<M: MemoryTr>(memory: &mut M, offset: usize, value: u8) {
    if let Some(mem_w) = M::memory_witness() {
        mem_w.as_mut(memory).set_byte_checked(offset, value);
    } else {
        memory.set(offset, &[value]);
    }
}

#[cold]
#[inline(never)]
fn halt_oog_threaded<W: InterpreterTypes>(ctx: *mut Interpreter<W>, sp: *mut U256) -> ThreadedRet {
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; fast handlers maintain
    // `base <= sp <= end` with initialized words in `[base, sp)`.
    let interp = unsafe {
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, sp);
        interp
    };
    let _ = interp.halt_oog();
    halt_return!()
}

#[cold]
#[inline(never)]
fn halt_underflow_threaded<W: InterpreterTypes>(
    ctx: *mut Interpreter<W>,
    sp: *mut U256,
    gas: u64,
) -> ThreadedRet {
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; fast handlers maintain
    // `base <= sp <= end` with initialized words in `[base, sp)`.
    let interp = unsafe {
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, sp);
        interp
    };
    interp.gas.set_remaining(gas);
    let _ = interp.halt_underflow();
    halt_return!()
}

#[cold]
#[inline(never)]
fn halt_overflow_threaded<W: InterpreterTypes>(
    ctx: *mut Interpreter<W>,
    sp: *mut U256,
    gas: u64,
) -> ThreadedRet {
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; fast handlers maintain
    // `base <= sp <= end` with initialized words in `[base, sp)`.
    let interp = unsafe {
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, sp);
        interp
    };
    interp.gas.set_remaining(gas);
    let _ = interp.halt_overflow();
    halt_return!()
}

#[cold]
#[inline(never)]
fn halt_result_threaded<W: InterpreterTypes>(
    ctx: *mut Interpreter<W>,
    sp: *mut U256,
    gas: u64,
    result: InstructionResult,
) -> ThreadedRet {
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; fast handlers maintain
    // `base <= sp <= end` with initialized words in `[base, sp)`.
    let interp = unsafe {
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, sp);
        interp
    };
    interp.gas.set_remaining(gas);
    let _ = interp.halt(result);
    halt_return!()
}

pub(crate) fn cold_trampoline<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    _stack_base: *mut U256,
    _stack_end: *mut U256,
) -> ThreadedRet {
    let has_raw_stack = !sp.is_null();
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; `ip` was advanced by 1 past the
    // dispatched opcode; `tbl` and `HostGuard` remain live for the frame. When `has_raw_stack`
    // is true, fast handlers maintained `base <= sp <= end` on concrete `Stack`.
    let next_ip = unsafe {
        let interp = &mut *ctx;
        if !unlikely(!has_raw_stack) {
            flush_stack_top(&mut interp.stack, sp);
        }
        interp.gas.set_remaining(gas);
        let opcode = *ip.sub(1);
        let instr: Instruction<W, H> = *(*tbl).get_unchecked(opcode as usize);
        let context = InstructionContext::<H, W>::from_installed(interp);
        instr.execute(ip, context)
    };
    if next_ip.is_null() {
        return halt_return!();
    }
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`.
    let (new_gas, raw_stack) = unsafe {
        let interp = &mut *ctx;
        let new_gas = interp.gas.remaining();
        let raw_stack = if !unlikely(!has_raw_stack) {
            W::Stack::stack_witness().and_then(|w| w.as_mut(&mut interp.stack).raw_ptrs())
        } else {
            None
        };
        (new_gas, raw_stack)
    };
    if !unlikely(!has_raw_stack) {
        if let Some((new_sp, new_base, new_end)) = raw_stack {
            dispatch_next!(next_ip, ctx, tbl, new_sp, new_gas, new_base, new_end);
        }
        // Custom handler installed `Stack::invalid()` mid-frame: finish via `cold_trampoline`.
        // SAFETY: `ctx` is uniquely borrowed with `HostGuard` live; `next_ip` and `tbl` are live.
        unsafe {
            continue_unfused_from_ctx(next_ip, ctx, tbl, new_gas);
        }
        return halt_return!();
    }
    let null = core::ptr::null_mut();
    dispatch_next!(next_ip, ctx, tbl, null, new_gas, null, null)
}

fn op_stop<W: InterpreterTypes, H: Host + ?Sized>(
    _ip: Ip,
    ctx: *mut Interpreter<W>,
    _tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    _stack_base: *mut U256,
    _stack_end: *mut U256,
) -> ThreadedRet {
    halt_result_threaded(ctx, sp, gas, InstructionResult::Stop)
}

fn op_invalid<W: InterpreterTypes, H: Host + ?Sized>(
    _ip: Ip,
    ctx: *mut Interpreter<W>,
    _tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    _stack_base: *mut U256,
    _stack_end: *mut U256,
) -> ThreadedRet {
    halt_result_threaded(ctx, sp, gas, InstructionResult::InvalidFEOpcode)
}

fn op_pop<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    let sp = unsafe { sp.sub(1) };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_push0<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::SHANGHAI)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, 0);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_push<const N: usize, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ip..ip+N` holds the immediate in padded analysed bytecode; `sp < stack_end`.
    let (next_ip, sp) = unsafe {
        crate::interpreter::words::write_be_immediate::<N>(ip, sp);
        (ip.add(N), sp.add(1))
    };
    dispatch_next!(next_ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(feature = "push-jump-fusion")]
fn op_push32_dispatch<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: PUSH32 has a padded immediate and a trailing STOP.
    let next = unsafe { *ip.add(32) };
    if (DUP2..=DUP16).contains(&next)
        // SAFETY: DUP cannot be the trailing STOP.
        && unsafe { *ip.add(33) == MUL }
    {
        tail_call!(op_push32_product::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: PUSH32 has a padded immediate and a trailing STOP. One slot is free.
    let (after, sp) = unsafe {
        crate::interpreter::words::write_be_immediate::<32>(ip, sp);
        (ip.add(32), sp.add(1))
    };
    dispatch_next_with_op!(next, after, ctx, tbl, sp, gas, stack_base, stack_end);
}

#[cfg(feature = "push-jump-fusion")]
#[inline(never)]
fn op_push32_product<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const PRODUCT: u64 = VERYLOW_COST * 2 + LOW_COST;
    let stock = &const { attach_fast_handlers::<W, H>([Instruction::unknown(); 256]) };
    let (mut ip, mut sp, mut gas) = (ip, sp, gas);
    loop {
        // SAFETY: the current PUSH32 is followed by its padded immediate and a STOP.
        let next = unsafe { *ip.add(32) };
        if !(DUP2..=DUP16).contains(&next)
            || gas < PRODUCT
            || (sp as usize) >= (stack_end.wrapping_sub(1) as usize)
        {
            break;
        }
        // PUSH32 contributes one word to the depth seen by DUP.
        let (src, missing) = check_stack_items(sp, stack_base, usize::from(next - DUP1));
        // SAFETY: DUP cannot be the trailing STOP. Both tables have 256 entries.
        if missing
            || unsafe {
                *ip.add(33) != MUL
                    || !core::ptr::fn_addr_eq(
                        (*tbl)[next as usize].threaded_,
                        stock[next as usize].threaded_,
                    )
            }
        {
            break;
        }
        // SAFETY: src and sp - 1 exist and there is room for both pushes. Read src before writing
        // in case of DUP2. matches_threaded checks MUL and ADD. Neither can be the trailing STOP.
        let (after, op) = unsafe {
            let c = crate::interpreter::words::read_be_immediate::<32>(ip);
            let value = c.wrapping_mul(src.read());
            gas -= PRODUCT;
            let mut pc = ip.add(34);
            if *pc == ADD && gas >= VERYLOW_COST {
                let dst = sp.sub(1);
                dst.write(dst.read().wrapping_add(value));
                gas -= VERYLOW_COST;
                pc = pc.add(1);
            } else {
                sp.write(value);
                sp = sp.add(1);
            }
            (pc, *pc)
        };
        // SAFETY: tbl is a live instruction table and PUSH32 cannot be the trailing STOP.
        if op == PUSH32
            && unsafe {
                core::ptr::fn_addr_eq(
                    (*tbl)[PUSH32 as usize].threaded_,
                    stock[PUSH32 as usize].threaded_,
                )
            }
        {
            // SAFETY: after points to a complete or padded PUSH32.
            ip = unsafe { after.add(1) };
        } else {
            dispatch_next_with_op!(op, after, ctx, tbl, sp, gas, stack_base, stack_end);
        }
    }
    tail_call!(op_push::<32, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
struct Push1Table<W: InterpreterTypes, H: Host + ?Sized>(core::marker::PhantomData<fn(&W, &H)>);

#[cfg(feature = "push-jump-fusion")]
impl<W: InterpreterTypes, H: Host + ?Sized> Push1Table<W, H> {
    const TABLE: [ThreadedHandler<W, H>; 256] = {
        let mut t: [ThreadedHandler<W, H>; 256] = [op_push::<1, W, H>; 256];
        t[ADD as usize] = op_push1_add::<W, H>;
        t[MUL as usize] = op_push1_mul::<W, H>;
        t[SUB as usize] = op_push1_sub::<W, H>;
        t[LT as usize] = op_push1_cmp::<1, W, H>;
        t[GT as usize] = op_push1_cmp::<2, W, H>;
        t[EQ as usize] = op_push1_cmp::<0, W, H>;
        t[AND as usize] = op_push1_bitand::<W, H>;
        t[SHL as usize] = op_push1_shl::<W, H>;
        t[SHR as usize] = op_push1_shr::<W, H>;
        t[CALLDATALOAD as usize] = op_push1_calldataload::<W, H>;
        t[MLOAD as usize] = op_push1_mload::<W, H>;
        t[MSTORE as usize] = op_push1_mstore::<W, H>;
        t[JUMP as usize] = op_push1_jump::<W, H>;
        t[JUMPI as usize] = op_push1_jumpi::<W, H>;
        t[PUSH1 as usize] = op_push1_push1::<W, H>;
        t[PUSH2 as usize] = op_push1_push2::<W, H>;
        t[DUP1 as usize] = op_push1_dup1::<W, H>;
        t[DUP2 as usize] = op_push1_dup::<2, W, H>;
        t[DUP3 as usize] = op_push1_dup::<3, W, H>;
        t[SWAP1 as usize] = op_push1_swap1::<W, H>;
        t[SWAP2 as usize] = op_push1_swap2::<W, H>;
        t
    };
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_dispatch<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: `ip` points at PUSH1's immediate byte and `ip + 1` is in padded bytecode.
    let next_op = unsafe { *ip.add(1) };
    // SAFETY: `Push1Table::TABLE` has 256 entries; `next_op as usize < 256`.
    let handler = unsafe { *Push1Table::<W, H>::TABLE.get_unchecked(next_op as usize) };
    tail_call!(handler(ip, ctx, tbl, sp, gas, stack_base, stack_end))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_add<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base` checked above; `ip` holds PUSH1's immediate.
        let ok = unsafe {
            let imm = *ip as u64;
            let top = sp.sub(1).cast::<u64>();
            let l0 = top.read();
            let (sum, carry) = l0.overflowing_add(imm);
            if !unlikely(carry) {
                top.write(sum);
                true
            } else {
                false
            }
        };
        if ok {
            // SAFETY: `*(ip + 1) == ADD` (not STOP), so `ip + 2` is in bounds.
            dispatch_next!(
                unsafe { ip.add(2) },
                ctx,
                tbl,
                sp,
                gas - COST,
                stack_base,
                stack_end
            );
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_mul<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST + LOW_COST;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base` checked above; `ip` holds PUSH1's immediate.
        let ok = unsafe {
            let top = sp.sub(1).cast::<u64>();
            if (top.add(1).read() | top.add(2).read() | top.add(3).read()) == 0 {
                let prod = (top.read() as u128) * (*ip as u128);
                top.write(prod as u64);
                top.add(1).write((prod >> 64) as u64);
                true
            } else {
                false
            }
        };
        if ok {
            // SAFETY: `*(ip + 1) == MUL` (not STOP), so `ip + 2` is in bounds.
            dispatch_next!(
                unsafe { ip.add(2) },
                ctx,
                tbl,
                sp,
                gas - COST,
                stack_base,
                stack_end
            );
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_bitand<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base`, `ip` holds PUSH1's immediate, and `*(ip + 1) == AND` (not STOP).
        let next_ip = unsafe {
            let imm = *ip as u64;
            let top = sp.sub(1).cast::<u64>();
            top.write(top.read() & imm);
            top.add(1).write(0);
            top.add(2).write(0);
            top.add(3).write(0);
            ip.add(2)
        };
        dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_sub<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base` checked above; `ip` holds PUSH1's immediate.
        let ok = unsafe {
            let top = sp.sub(1).cast::<u64>();
            if (top.add(1).read() | top.add(2).read() | top.add(3).read()) == 0 {
                let imm = *ip as u64;
                let (diff, borrow) = imm.overflowing_sub(top.read());
                top.write(diff);
                if unlikely(borrow) {
                    top.add(1).write(u64::MAX);
                    top.add(2).write(u64::MAX);
                    top.add(3).write(u64::MAX);
                }
                true
            } else {
                false
            }
        };
        if ok {
            // SAFETY: `*(ip + 1) == SUB` (not STOP), so `ip + 2` is in bounds.
            dispatch_next!(
                unsafe { ip.add(2) },
                ctx,
                tbl,
                sp,
                gas - COST,
                stack_base,
                stack_end
            );
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

/// Fused `PUSH1 imm; {EQ=0, LT=1, GT=2}` with 4-op `PUSH2 dst; JUMPI` lookahead.
#[cfg(feature = "push-jump-fusion")]
fn op_push1_cmp<const KIND: u8, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    if !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base`; `ip` holds PUSH1's immediate and `*(ip + 1)` is EQ/LT/GT
        // (not STOP), so `ip + 2` is in bounds; if `*(ip + 2) == PUSH2`, `ip + 5` is too.
        let (res, is_push2_jumpi) = unsafe {
            let imm = *ip as u64;
            let l = (*sp.sub(1)).as_limbs();
            let hi_zero = (l[1] | l[2] | l[3]) == 0;
            let res = if KIND == 0 {
                hi_zero && l[0] == imm
            } else if KIND == 1 {
                !hi_zero || imm < l[0]
            } else {
                hi_zero && imm > l[0]
            };
            (res, *ip.add(2) == PUSH2 && *ip.add(5) == JUMPI)
        };
        if is_push2_jumpi {
            // SAFETY: `ip + 2` is PUSH2 and `ip + 5` is JUMPI (not STOP), so `ip + 6` is in bounds.
            let (push2_imm_ip, fallthrough_ip) = unsafe { (ip.add(3), ip.add(6)) };
            if let Some((next_ip, new_gas)) =
                finish_cond_jump_threaded::<
                    { VERYLOW_COST * 3 + HIGH_COST },
                    { VERYLOW_COST * 3 + HIGH_COST + DEST_COST },
                    W,
                >(ctx, push2_imm_ip, fallthrough_ip, gas, res)
            {
                // SAFETY: `sp > stack_base` checked above.
                let new_sp = unsafe { sp.sub(1) };
                dispatch_next!(next_ip, ctx, tbl, new_sp, new_gas, stack_base, stack_end);
            }
        } else {
            const COST: u64 = VERYLOW_COST * 2;
            if !unlikely(gas < COST) {
                // SAFETY: `sp > stack_base`; `*(ip + 1)` is not STOP.
                let next_ip = unsafe {
                    write_u64_word(sp.sub(1), u64::from(res));
                    ip.add(2)
                };
                dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
            }
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_jump<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST + MID_COST + DEST_COST;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) {
        // SAFETY: `ip` holds PUSH1's immediate; `ctx` is uniquely borrowed by `run_threaded`.
        let (offset, bc) = unsafe { (*ip as usize, &mut (*ctx).bytecode) };
        if bc.is_valid_legacy_jump(offset) {
            // SAFETY: valid JUMPDEST in padded bytecode has at least one byte after it.
            let next_ip = unsafe { bc.jump_target(offset).add(1) };
            dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_jumpi<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    if !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base` checked above.
        let taken = unsafe { !(*sp.sub(1)).is_zero() };
        if taken {
            const TAKEN_COST: u64 = VERYLOW_COST + HIGH_COST + DEST_COST;
            // SAFETY: `ip` holds PUSH1's immediate; `ctx` is uniquely borrowed by `run_threaded`.
            let (offset, bc) = unsafe { (*ip as usize, &mut (*ctx).bytecode) };
            if bc.is_valid_legacy_jump(offset) && !unlikely(gas < TAKEN_COST) {
                // SAFETY: valid JUMPDEST in padded bytecode has at least one byte after it,
                // and `sp > stack_base` was checked above.
                let (next_ip, new_sp) = unsafe { (bc.jump_target(offset).add(1), sp.sub(1)) };
                dispatch_next!(
                    next_ip,
                    ctx,
                    tbl,
                    new_sp,
                    gas - TAKEN_COST,
                    stack_base,
                    stack_end
                );
            }
        } else {
            const FALL_COST: u64 = VERYLOW_COST + HIGH_COST;
            if !unlikely(gas < FALL_COST) {
                // SAFETY: `sp > stack_base` and `*(ip + 1) == JUMPI` (not STOP), so `ip + 2` is in bounds.
                let (next_ip, new_sp) = unsafe { (ip.add(2), sp.sub(1)) };
                dispatch_next!(
                    next_ip,
                    ctx,
                    tbl,
                    new_sp,
                    gas - FALL_COST,
                    stack_base,
                    stack_end
                );
            }
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_push1<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: `*(ip + 1) == PUSH1`, so `ip + 2` is its immediate and `ip + 3` is in padded bytecode.
    let op3 = unsafe { *ip.add(3) };
    if op3 == MSTORE {
        const COST: u64 = VERYLOW_COST * 3;
        if !unlikely(gas < COST)
            && !unlikely((stack_end as usize) - (sp as usize) < 2 * core::mem::size_of::<U256>())
        {
            // SAFETY: `*(ip + 1) == PUSH1` so `ip + 2` holds its immediate; `ctx` is uniquely borrowed.
            let (offset, fits) = unsafe {
                let offset = *ip.add(2) as usize;
                let interp = &*ctx;
                (
                    offset,
                    crate::interpreter::memory_fits_word(&interp.gas, &interp.memory, offset),
                )
            };
            if !unlikely(!fits) {
                // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; `*(ip + 3) == MSTORE`
                // (not STOP), so `ip + 4` is in bounds.
                let next_ip = unsafe {
                    let val = U256::from_limbs([*ip as u64, 0, 0, 0]);
                    store_u256_checked(&mut (*ctx).memory, offset, &val);
                    ip.add(4)
                };
                dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
            }
        }
    } else {
        // When `op3` is itself a fused PUSH1 follow-up (other than PUSH1), fall back so
        // the second PUSH1 fuses with `op3` instead of stealing a higher-value fusion.
        // SAFETY: `Push1Table::TABLE` has 256 entries; `op3 as usize < 256`.
        let op3_handler = unsafe { *Push1Table::<W, H>::TABLE.get_unchecked(op3 as usize) };
        let op3_is_plain =
            core::ptr::fn_addr_eq(op3_handler, op_push::<1, W, H> as ThreadedHandler<W, H>)
                || op3 == PUSH1;
        if op3_is_plain {
            const COST: u64 = VERYLOW_COST * 2;
            if !unlikely(gas < COST)
                && !unlikely(
                    (stack_end as usize) - (sp as usize) < 2 * core::mem::size_of::<U256>(),
                )
            {
                // SAFETY: 2 free stack slots checked above; `ip + 3` is in padded bytecode.
                let (next_ip, new_sp) = unsafe {
                    write_u64_word(sp, *ip as u64);
                    write_u64_word(sp.add(1), *ip.add(2) as u64);
                    (ip.add(3), sp.add(2))
                };
                dispatch_next_with_op!(
                    op3,
                    next_ip,
                    ctx,
                    tbl,
                    new_sp,
                    gas - COST,
                    stack_base,
                    stack_end
                );
            }
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_push2<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: `*(ip + 1) == PUSH2`, so `ip + 2..ip + 4` are its immediates and `ip + 4` is in bounds.
    if unsafe { *ip.add(4) } == JUMP
        && !unlikely((stack_end as usize) - (sp as usize) < 2 * core::mem::size_of::<U256>())
    {
        const COST: u64 = VERYLOW_COST * 2 + MID_COST + DEST_COST;
        // SAFETY: `*(ip + 1) == PUSH2` so `ip + 2..ip + 4` are in bounds; `ctx` is uniquely borrowed.
        let (offset, bc) = unsafe {
            (
                ((*ip.add(2) as usize) << 8) | (*ip.add(3) as usize),
                &mut (*ctx).bytecode,
            )
        };
        if bc.is_valid_legacy_jump(offset) && !unlikely(gas < COST) {
            // SAFETY: valid JUMPDEST in padded bytecode; `sp < stack_end`.
            let (next_ip, new_sp) = unsafe {
                write_u64_word(sp, *ip as u64);
                (bc.jump_target(offset).add(1), sp.add(1))
            };
            dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_dup<const N: usize, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const { assert!(N >= 2 && N <= 16) };
    const COST: u64 = VERYLOW_COST * 2;
    let (src_word, underflow) = if N == 2 {
        (sp.wrapping_sub(1), sp == stack_base)
    } else {
        check_stack_items(sp, stack_base, N - 1)
    };
    if !unlikely(gas < COST)
        && !unlikely((stack_end as usize) - (sp as usize) < 2 * core::mem::size_of::<U256>())
        && !unlikely(underflow)
    {
        // SAFETY: at least `N - 1` words below `sp` and 2 free slots at `sp..stack_end`;
        // `*(ip + 1) == DUP{N}` (not STOP).
        let (next_ip, new_sp) = unsafe {
            let src = src_word.cast::<u64>();
            let dst = sp.add(1).cast::<u64>();
            dst.write(src.read());
            dst.add(1).write(src.add(1).read());
            dst.add(2).write(src.add(2).read());
            dst.add(3).write(src.add(3).read());
            write_u64_word(sp, *ip as u64);
            (ip.add(2), sp.add(2))
        };
        dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_swap2<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    let (slot, underflow) = check_stack_items(sp, stack_base, 2);
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(underflow) {
        // SAFETY: at least 2 words below `sp`, `sp < stack_end`, and `*(ip + 1) == SWAP2` (not STOP).
        let (next_ip, new_sp) = unsafe {
            let src = slot.cast::<u64>();
            let dst = sp.cast::<u64>();
            let l0 = src.read();
            let l1 = src.add(1).read();
            let l2 = src.add(2).read();
            let l3 = src.add(3).read();
            dst.write(l0);
            dst.add(1).write(l1);
            dst.add(2).write(l2);
            dst.add(3).write(l3);
            write_u64_word(slot, *ip as u64);
            (ip.add(2), sp.add(1))
        };
        dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_shl<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`.
    if !unlikely(gas < COST)
        && !unlikely(sp == stack_end)
        && !unlikely(sp == stack_base)
        && !unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::CONSTANTINOPLE))
    {
        // SAFETY: `sp > stack_base`, `*ip < 256`, and `*(ip + 1) == SHL` (not STOP).
        let next_ip = unsafe {
            shl_in_place(sp.sub(1), *ip as u32);
            ip.add(2)
        };
        dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_shr<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`.
    if !unlikely(gas < COST)
        && !unlikely(sp == stack_end)
        && !unlikely(sp == stack_base)
        && !unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::CONSTANTINOPLE))
    {
        // SAFETY: `sp > stack_base`, `*ip < 256`, and `*(ip + 1) == SHR` (not STOP).
        let next_ip = unsafe {
            shr_in_place(sp.sub(1), *ip as u32);
            ip.add(2)
        };
        dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_calldataload<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) {
        // SAFETY: `sp < stack_end`, `ip` holds PUSH1's immediate, `*(ip + 1) == CALLDATALOAD`
        // (not STOP), and `ctx` is uniquely borrowed by `run_threaded`.
        let (next_ip, new_sp) = unsafe {
            let offset = *ip as usize;
            read_calldata_word(&*ctx, offset, sp);
            (ip.add(2), sp.add(1))
        };
        dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_mload<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) {
        // SAFETY: `ip` holds PUSH1's immediate; `ctx` is uniquely borrowed by `run_threaded`.
        let (offset, fits) = unsafe {
            let offset = *ip as usize;
            let interp = &*ctx;
            (
                offset,
                crate::interpreter::memory_fits_word(&interp.gas, &interp.memory, offset),
            )
        };
        if !unlikely(!fits) {
            // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; `sp < stack_end`
            // and `*(ip + 1) == MLOAD` (not STOP), so `ip + 2` is in bounds.
            let (next_ip, new_sp) = unsafe {
                let val = (*ctx).memory.get_u256(offset);
                sp.write(val);
                (ip.add(2), sp.add(1))
            };
            dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_mstore<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `ip` holds PUSH1's immediate; `ctx` is uniquely borrowed by `run_threaded`.
        let (offset, fits) = unsafe {
            let offset = *ip as usize;
            let interp = &*ctx;
            (
                offset,
                crate::interpreter::memory_fits_word(&interp.gas, &interp.memory, offset),
            )
        };
        if !unlikely(!fits) {
            // SAFETY: `sp > stack_base`, `ctx` is uniquely borrowed by `run_threaded`,
            // and `*(ip + 1) == MSTORE` (not STOP), so `ip + 2` is in bounds.
            let (next_ip, new_sp) = unsafe {
                let new_sp = sp.sub(1);
                store_u256_checked(&mut (*ctx).memory, offset, &*new_sp);
                (ip.add(2), new_sp)
            };
            dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
        }
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_dup1<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST)
        && !unlikely((stack_end as usize) - (sp as usize) < 2 * core::mem::size_of::<U256>())
    {
        // SAFETY: at least 2 free slots sit at `sp..stack_end`; `*(ip + 1) == DUP1` (not STOP).
        let (next_ip, new_sp) = unsafe {
            let imm = *ip as u64;
            write_u64_word(sp, imm);
            write_u64_word(sp.add(1), imm);
            (ip.add(2), sp.add(2))
        };
        dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push1_swap1<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    const COST: u64 = VERYLOW_COST * 2;
    if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
        // SAFETY: `sp > stack_base`, `sp < stack_end`, and `*(ip + 1) == SWAP1` (not STOP).
        let (next_ip, new_sp) = unsafe {
            let src = sp.sub(1).cast::<u64>();
            let dst = sp.cast::<u64>();
            let l0 = src.read();
            let l1 = src.add(1).read();
            let l2 = src.add(2).read();
            let l3 = src.add(3).read();
            dst.write(l0);
            dst.add(1).write(l1);
            dst.add(2).write(l2);
            dst.add(3).write(l3);
            write_u64_word(sp.sub(1), *ip as u64);
            (ip.add(2), sp.add(1))
        };
        dispatch_next!(next_ip, ctx, tbl, new_sp, gas - COST, stack_base, stack_end);
    }
    tail_call!(op_push::<1, W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

#[cfg(feature = "push-jump-fusion")]
fn op_push20<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // Fast path for Solidity's 20-byte address mask (`0xff..ff`): skip byte-swapping and
    // fuse directly when followed by `AND`.
    // SAFETY: `ip..ip+20` holds the PUSH20 immediate and `ip+20` is in padded bytecode.
    let all_ff = unsafe {
        let w0 = ip.cast::<u64>().read_unaligned();
        let w1 = ip.add(8).cast::<u64>().read_unaligned();
        (w0 & w1) == u64::MAX && ip.add(16).cast::<u32>().read_unaligned() == u32::MAX
    };
    if all_ff {
        // SAFETY: `ip + 20` is in padded bytecode.
        if unsafe { *ip.add(20) } == AND {
            const COST: u64 = VERYLOW_COST * 2;
            if !unlikely(gas < COST) && !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
                // SAFETY: `sp > stack_base`; `*(ip + 20) == AND` (not STOP), so `ip + 21` is in bounds.
                let next_ip = unsafe {
                    let top = sp.sub(1).cast::<u64>();
                    top.add(2).write(top.add(2).read() & 0xffff_ffff);
                    top.add(3).write(0);
                    ip.add(21)
                };
                dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
            }
        }
        let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
        if unlikely(sp == stack_end) {
            return halt_overflow_threaded(ctx, sp, gas);
        }
        // SAFETY: `sp < stack_end`; `ip + 20` is in padded bytecode.
        let (next_ip, sp) = unsafe {
            let out = sp.cast::<u64>();
            out.write(u64::MAX);
            out.add(1).write(u64::MAX);
            out.add(2).write(0xffff_ffff);
            out.add(3).write(0);
            (ip.add(20), sp.add(1))
        };
        dispatch_next!(next_ip, ctx, tbl, sp, gas, stack_base, stack_end);
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ip..ip+20` holds the immediate in padded analysed bytecode; `sp < stack_end`.
    let (next_ip, sp) = unsafe {
        crate::interpreter::words::write_be_immediate::<20>(ip, sp);
        (ip.add(20), sp.add(1))
    };
    dispatch_next!(next_ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_dup<const N: usize, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (src_word, underflow) = if N == 1 {
        (sp.wrapping_sub(1), sp == stack_base)
    } else {
        check_stack_items(sp, stack_base, N)
    };
    // REVM's `stack::dup` reports `StackOverflow` on both overflow and underflow.
    if unlikely(sp == stack_end) || unlikely(underflow) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp < stack_end` and at least `N` initialized words sit below `sp`.
    let sp = unsafe {
        let src = src_word.cast::<u64>();
        let dst = sp.cast::<u64>();
        dst.write(src.read());
        dst.add(1).write(src.add(1).read());
        dst.add(2).write(src.add(2).read());
        dst.add(3).write(src.add(3).read());
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_swap<const N: usize, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (b_word, underflow) = check_stack_items(sp, stack_base, N + 1);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least `N + 1` initialized words sit below `sp`; `sp-1` and `b_word` are disjoint.
    // Swapping two limbs at a time keeps peak live scratch registers within RV64's 8 temporaries.
    unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = b_word.cast::<u64>();
        let a0 = a.read();
        let a1 = a.add(1).read();
        let b0 = b.read();
        let b1 = b.add(1).read();
        a.write(b0);
        a.add(1).write(b1);
        b.write(a0);
        b.add(1).write(a1);
        let a2 = a.add(2).read();
        let a3 = a.add(3).read();
        let b2 = b.add(2).read();
        let b3 = b.add(3).read();
        a.add(2).write(b2);
        a.add(3).write(b3);
        b.add(2).write(a2);
        b.add(3).write(a3);
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_add<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: the stack check covers both initialized words.
    let (sum, wide) = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let (sum, carry) = a.read().overflowing_add(dst.cast::<u64>().read());
        let hi = a.add(1).read() | a.add(2).read() | a.add(3).read();
        (sum, hi | u64::from(carry))
    };
    if unlikely(wide != 0) {
        tail_call!(op_add_wide::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: the low limb did not carry and the popped addend fits in that limb.
    // The other addend's upper limbs are already in their result slots.
    let sp = unsafe {
        dst.cast::<u64>().write(sum);
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_add_wide<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked gas and at least 2 words below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).read();
        let dst = sp.sub(2);
        dst.write(a.wrapping_add(dst.read()));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_sub<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let hi = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        a.add(2).read() | a.add(3).read() | b.add(2).read() | b.add(3).read()
    };
    if unlikely(hi != 0) {
        tail_call!(op_sub_wide::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `hi == 0` guarantees `b[2]` and `b[3]` are zero; overwrite only on borrow.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        let a0 = a.read();
        let b0 = b.read();
        let a1 = a.add(1).read();
        let b1 = b.add(1).read();
        let (d0, borrow0) = a0.overflowing_sub(b0);
        let (t1, c1a) = a1.overflowing_sub(b1);
        let (d1, c1b) = t1.overflowing_sub(borrow0 as u64);
        b.write(d0);
        b.add(1).write(d1);
        if unlikely(c1a | c1b) {
            b.add(2).write(u64::MAX);
            b.add(3).write(u64::MAX);
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_sub_wide<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked gas and at least 2 words below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).read();
        let dst = sp.sub(2);
        dst.write(a.wrapping_sub(dst.read()));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_mul<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let hi = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        a.add(1).read()
            | a.add(2).read()
            | a.add(3).read()
            | b.add(1).read()
            | b.add(2).read()
            | b.add(3).read()
    };
    if unlikely(hi != 0) {
        tail_call!(op_mul_wide::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `hi == 0` guarantees `b[2]` and `b[3]` are already zero.
    let sp = unsafe {
        let a0 = sp.sub(1).cast::<u64>().read();
        let b = dst.cast::<u64>();
        let prod = (a0 as u128) * (b.read() as u128);
        b.write(prod as u64);
        b.add(1).write((prod >> 64) as u64);
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mul_wide<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked gas and at least 2 words below `sp`.
    let is_128 = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = sp.sub(2).cast::<u64>();
        (a.add(2).read() | a.add(3).read() | b.add(2).read() | b.add(3).read()) == 0
    };
    if unlikely(!is_128) {
        tail_call!(op_mul_slow::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `a[2..4] == 0` and `b[2..4] == 0`.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = sp.sub(2).cast::<u64>();
        let a0 = a.read() as u128;
        let a1 = a.add(1).read() as u128;
        let b0 = b.read() as u128;
        let b1 = b.add(1).read() as u128;
        let p00 = a0 * b0;
        b.write(p00 as u64);
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let (mid, c1) = p01.overflowing_add(p10);
        let (mid, c2) = mid.overflowing_add(p00 >> 64);
        b.add(1).write(mid as u64);
        let hi = a1 * b1 + (mid >> 64) + ((u128::from(c1) + u128::from(c2)) << 64);
        b.add(2).write(hi as u64);
        b.add(3).write((hi >> 64) as u64);
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mul_slow<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked gas and at least 2 words below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = sp.sub(2).cast::<u64>();
        let a1 = a.add(1).read();
        let a2 = a.add(2).read();
        let a3 = a.add(3).read();
        if (a1 | a2 | a3) == 0 {
            let w = a.read() as u128;
            let p0 = (b.read() as u128) * w;
            let p1 = (b.add(1).read() as u128) * w + (p0 >> 64);
            let p2 = (b.add(2).read() as u128) * w + (p1 >> 64);
            let p3 = b
                .add(3)
                .read()
                .wrapping_mul(w as u64)
                .wrapping_add((p2 >> 64) as u64);
            b.write(p0 as u64);
            b.add(1).write(p1 as u64);
            b.add(2).write(p2 as u64);
            b.add(3).write(p3);
        } else {
            let b1 = b.add(1).read();
            let b2 = b.add(2).read();
            let b3 = b.add(3).read();
            if (b1 | b2 | b3) == 0 {
                let w = b.read() as u128;
                let p0 = (a.read() as u128) * w;
                let p1 = (a1 as u128) * w + (p0 >> 64);
                let p2 = (a2 as u128) * w + (p1 >> 64);
                let p3 = a3.wrapping_mul(w as u64).wrapping_add((p2 >> 64) as u64);
                b.write(p0 as u64);
                b.add(1).write(p1 as u64);
                b.add(2).write(p2 as u64);
                b.add(3).write(p3);
            } else {
                let a_val = sp.sub(1).read();
                let dst = sp.sub(2);
                dst.write(a_val.wrapping_mul(dst.read()));
            }
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_div<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`; `new_sp` and `dst` are distinct.
    let new_sp = unsafe {
        let new_sp = sp.sub(1);
        arithmetic::div_word_ref(&*new_sp, &mut *dst);
        new_sp
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_sdiv<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let new_sp = unsafe {
        let new_sp = sp.sub(1);
        dst.write(i256::i256_div(new_sp.read(), dst.read()));
        new_sp
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_rem<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`; `new_sp` and `dst` are distinct.
    let new_sp = unsafe {
        let new_sp = sp.sub(1);
        arithmetic::rem_word(&*new_sp, &mut *dst);
        new_sp
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_smod<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let new_sp = unsafe {
        let new_sp = sp.sub(1);
        dst.write(i256::i256_mod(new_sp.read(), dst.read()));
        new_sp
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_addmod<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, MID_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 3);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 3 initialized words sit below `sp`; `op1`, `op2`, and `dst` are distinct.
    let new_sp = unsafe {
        let op1 = sp.sub(1);
        let op2 = sp.sub(2);
        arithmetic::add_mod(&*op1, &*op2, &mut *dst);
        op2
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_mulmod<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, MID_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 3);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 3 initialized words sit below `sp`; `op1`, `op2`, and `dst` are distinct.
    let new_sp = unsafe {
        let op1 = sp.sub(1);
        let op2 = sp.sub(2);
        arithmetic::mul_mod(&*op1, &*op2, &mut *dst);
        op2
    };
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_signextend<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let ext = (*sp.sub(1)).as_limbs();
        if (ext[1] | ext[2] | ext[3]) == 0 && ext[0] < 31 {
            let e = ext[0] as usize;
            let limb_idx = e >> 3;
            let shift = 56 - ((e & 7) << 3);
            let x = dst.cast::<u64>();
            let shifted = (x.add(limb_idx).read() << shift) as i64;
            let sext = (shifted >> shift) as u64;
            let fill = (shifted >> 63) as u64;
            x.add(limb_idx).write(sext);
            let mut j = limb_idx + 1;
            while j < 4 {
                x.add(j).write(fill);
                j += 1;
            }
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[inline(always)]
fn slt_words(a: &[u64; 4], b: &[u64; 4]) -> bool {
    if a[3] != b[3] {
        (a[3] as i64) < (b[3] as i64)
    } else if a[2] != b[2] {
        a[2] < b[2]
    } else if a[1] != b[1] {
        a[1] < b[1]
    } else {
        a[0] < b[0]
    }
}

fn op_slt<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let res = slt_words((*sp.sub(1)).as_limbs(), (*dst).as_limbs());
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_sgt<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let res = slt_words((*dst).as_limbs(), (*sp.sub(1)).as_limbs());
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_bitand<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        b.write(a.read() & b.read());
        b.add(1).write(a.add(1).read() & b.add(1).read());
        b.add(2).write(a.add(2).read() & b.add(2).read());
        b.add(3).write(a.add(3).read() & b.add(3).read());
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_bitor<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        b.write(a.read() | b.read());
        b.add(1).write(a.add(1).read() | b.add(1).read());
        b.add(2).write(a.add(2).read() | b.add(2).read());
        b.add(3).write(a.add(3).read() | b.add(3).read());
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_bitxor<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let a = sp.sub(1).cast::<u64>();
        let b = dst.cast::<u64>();
        b.write(a.read() ^ b.read());
        b.add(1).write(a.add(1).read() ^ b.add(1).read());
        b.add(2).write(a.add(2).read() ^ b.add(2).read());
        b.add(3).write(a.add(3).read() ^ b.add(3).read());
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_not<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    unsafe {
        let w = sp.sub(1).cast::<u64>();
        w.write(!w.read());
        w.add(1).write(!w.add(1).read());
        w.add(2).write(!w.add(2).read());
        w.add(3).write(!w.add(3).read());
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_byte<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let idx = (*sp.sub(1)).as_limbs();
        let val = if (idx[1] | idx[2] | idx[3]) == 0 && idx[0] < 32 {
            let le_idx = 31 - (idx[0] as usize);
            let limb = dst.cast::<u64>().add(le_idx >> 3).read();
            (limb >> ((le_idx & 7) << 3)) & 0xff
        } else {
            0
        };
        write_u64_word(dst, val);
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[inline(always)]
unsafe fn shl_in_place(dst: *mut U256, shift: u32) {
    debug_assert!(shift < 256);
    let w = shift >> 6;
    let b = shift & 63;
    let out = dst.cast::<u64>();
    if w == 0 {
        if b != 0 {
            let inv = 64 - b;
            let d3 = out.add(3).read();
            let d2 = out.add(2).read();
            out.add(3).write((d3 << b) | (d2 >> inv));
            let d1 = out.add(1).read();
            out.add(2).write((d2 << b) | (d1 >> inv));
            let d0 = out.read();
            out.add(1).write((d1 << b) | (d0 >> inv));
            out.write(d0 << b);
        }
    } else if w == 1 {
        let d2 = out.add(2).read();
        let d1 = out.add(1).read();
        let d0 = out.read();
        if b == 0 {
            out.add(3).write(d2);
            out.add(2).write(d1);
            out.add(1).write(d0);
        } else {
            let inv = 64 - b;
            out.add(3).write((d2 << b) | (d1 >> inv));
            out.add(2).write((d1 << b) | (d0 >> inv));
            out.add(1).write(d0 << b);
        }
        out.write(0);
    } else if w == 2 {
        let d1 = out.add(1).read();
        let d0 = out.read();
        if b == 0 {
            out.add(3).write(d1);
            out.add(2).write(d0);
        } else {
            let inv = 64 - b;
            out.add(3).write((d1 << b) | (d0 >> inv));
            out.add(2).write(d0 << b);
        }
        out.add(1).write(0);
        out.write(0);
    } else {
        let d0 = out.read();
        out.add(3).write(d0 << b);
        out.add(2).write(0);
        out.add(1).write(0);
        out.write(0);
    }
}

#[inline(always)]
unsafe fn shr_in_place(dst: *mut U256, shift: u32) {
    debug_assert!(shift < 256);
    let w = shift >> 6;
    let b = shift & 63;
    let out = dst.cast::<u64>();
    if w == 3 {
        let d3 = out.add(3).read();
        out.write(d3 >> b);
        out.add(1).write(0);
        out.add(2).write(0);
        out.add(3).write(0);
    } else if w == 2 {
        let d2 = out.add(2).read();
        let d3 = out.add(3).read();
        if b == 0 {
            out.write(d2);
            out.add(1).write(d3);
        } else {
            let inv = 64 - b;
            out.write((d2 >> b) | (d3 << inv));
            out.add(1).write(d3 >> b);
        }
        out.add(2).write(0);
        out.add(3).write(0);
    } else if w == 1 {
        let d1 = out.add(1).read();
        let d2 = out.add(2).read();
        let d3 = out.add(3).read();
        if b == 0 {
            out.write(d1);
            out.add(1).write(d2);
            out.add(2).write(d3);
        } else {
            let inv = 64 - b;
            out.write((d1 >> b) | (d2 << inv));
            out.add(1).write((d2 >> b) | (d3 << inv));
            out.add(2).write(d3 >> b);
        }
        out.add(3).write(0);
    } else if b != 0 {
        let inv = 64 - b;
        let d0 = out.read();
        let d1 = out.add(1).read();
        out.write((d0 >> b) | (d1 << inv));
        let d2 = out.add(2).read();
        out.add(1).write((d1 >> b) | (d2 << inv));
        let d3 = out.add(3).read();
        out.add(2).write((d2 >> b) | (d3 << inv));
        out.add(3).write(d3 >> b);
    }
}

fn op_shl<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::CONSTANTINOPLE)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let s = (*sp.sub(1)).as_limbs();
        if unlikely((s[1] | s[2] | s[3]) != 0 || s[0] >= 256) {
            write_u64_word(dst, 0);
        } else {
            shl_in_place(dst, s[0] as u32);
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_shr<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::CONSTANTINOPLE)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let s = (*sp.sub(1)).as_limbs();
        if unlikely((s[1] | s[2] | s[3]) != 0 || s[0] >= 256) {
            write_u64_word(dst, 0);
        } else {
            shr_in_place(dst, s[0] as u32);
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_sar<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::CONSTANTINOPLE)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let s = (*sp.sub(1)).as_limbs();
        let out = dst.cast::<u64>();
        if unlikely((s[1] | s[2] | s[3]) != 0 || s[0] >= 256) {
            let fill = ((out.add(3).read() as i64) >> 63) as u64;
            out.write(fill);
            out.add(1).write(fill);
            out.add(2).write(fill);
            out.add(3).write(fill);
        } else {
            let shift = s[0] as u32;
            let w = shift >> 6;
            let b = shift & 63;
            if w == 0 {
                if b != 0 {
                    let inv = 64 - b;
                    let d0 = out.read();
                    let d1 = out.add(1).read();
                    out.write((d0 >> b) | (d1 << inv));
                    let d2 = out.add(2).read();
                    out.add(1).write((d1 >> b) | (d2 << inv));
                    let d3 = out.add(3).read();
                    out.add(2).write((d2 >> b) | (d3 << inv));
                    out.add(3).write(((d3 as i64) >> b) as u64);
                }
            } else if w == 1 {
                let d1 = out.add(1).read();
                let d2 = out.add(2).read();
                let d3 = out.add(3).read();
                let fill = ((d3 as i64) >> 63) as u64;
                if b == 0 {
                    out.write(d1);
                    out.add(1).write(d2);
                    out.add(2).write(d3);
                } else {
                    let inv = 64 - b;
                    out.write((d1 >> b) | (d2 << inv));
                    out.add(1).write((d2 >> b) | (d3 << inv));
                    out.add(2).write(((d3 as i64) >> b) as u64);
                }
                out.add(3).write(fill);
            } else if w == 2 {
                let d2 = out.add(2).read();
                let d3 = out.add(3).read();
                let fill = ((d3 as i64) >> 63) as u64;
                if b == 0 {
                    out.write(d2);
                    out.add(1).write(d3);
                } else {
                    let inv = 64 - b;
                    out.write((d2 >> b) | (d3 << inv));
                    out.add(1).write(((d3 as i64) >> b) as u64);
                }
                out.add(2).write(fill);
                out.add(3).write(fill);
            } else {
                let d3 = out.add(3).read();
                let fill = ((d3 as i64) >> 63) as u64;
                out.write(((d3 as i64) >> b) as u64);
                out.add(1).write(fill);
                out.add(2).write(fill);
                out.add(3).write(fill);
            }
        }
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_clz<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, LOW_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::OSAKA)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    unsafe {
        let top = sp.sub(1);
        write_u64_word(top, (*top).leading_zeros() as u64);
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_keccak256<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, KECCAK256_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 words sit below `sp`; matches `popn_top!([offset], top, interp)`.
    let new_sp = unsafe { sp.sub(1) };
    let len_limbs = unsafe { (*dst).as_limbs() };
    if unlikely(
        (len_limbs[0] > usize::MAX as u64) | ((len_limbs[1] | len_limbs[2] | len_limbs[3]) != 0),
    ) {
        return halt_result_threaded(ctx, new_sp, gas, InstructionResult::InvalidOperandOOG);
    }
    let len = len_limbs[0] as usize;
    // SAFETY: `ctx` and `HostGuard` remain live across the frame.
    let dyn_cost = unsafe {
        (*(*ctx).host.as_ptr::<H>())
            .gas_params()
            .keccak256_cost(len)
    };
    if unlikely(gas < dyn_cost) {
        return halt_oog_threaded(ctx, new_sp);
    }
    let gas = gas - dyn_cost;
    if unlikely(len == 0) {
        // SAFETY: `dst` points at the top stack slot.
        unsafe { dst.write(KECCAK_EMPTY_U256) };
        dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end);
    }
    // SAFETY: `new_sp` points at the popped offset word below `sp`.
    let from_limbs = unsafe { (*new_sp).as_limbs() };
    if unlikely(
        (from_limbs[0] > usize::MAX as u64)
            | ((from_limbs[1] | from_limbs[2] | from_limbs[3]) != 0),
    ) {
        return halt_result_threaded(ctx, new_sp, gas, InstructionResult::InvalidOperandOOG);
    }
    let from = from_limbs[0] as usize;
    // SAFETY: `ctx` and `HostGuard` remain live across `run_threaded`; `resize_memory`
    // never mutates `interp.stack`, and `dst` points at the top stack slot below `new_sp`.
    let res_gas = unsafe {
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, new_sp);
        interp.gas.set_remaining(gas);
        let gas_params = (*interp.host.as_ptr::<H>()).gas_params();
        if !interp.resize_memory(gas_params, from, len) {
            return halt_return!();
        }
        let hash = match W::Memory::memory_witness() {
            Some(mem_w) => mem_w
                .as_ref(&interp.memory)
                .keccak256_slice_checked(from, len),
            None => primitives::keccak256(interp.memory.slice_len(from, len).as_ref()),
        };
        let res_gas = interp.gas.remaining();
        crate::interpreter::words::read_u256_be_dense_into(&hash.0, dst);
        res_gas
    };
    dispatch_next!(ip, ctx, tbl, new_sp, res_gas, stack_base, stack_end)
}

fn op_address<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `Address` is 20 bytes; `sp < stack_end`.
    let sp = unsafe {
        let addr = (*ctx).input.target_address();
        crate::interpreter::words::write_be_immediate::<20>(addr.as_ptr(), sp);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_caller<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `Address` is 20 bytes; `sp < stack_end`.
    let sp = unsafe {
        let addr = (*ctx).input.caller_address();
        crate::interpreter::words::write_be_immediate::<20>(addr.as_ptr(), sp);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_callvalue<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `sp < stack_end`.
    let sp = unsafe {
        sp.write((*ctx).input.call_value());
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_timestamp<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` and `HostGuard` are live; `sp < stack_end`.
    let sp = unsafe {
        sp.write((*(*ctx).host.as_ptr::<H>()).timestamp());
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
unsafe fn read_calldata_shared_generic<M: MemoryTr>(
    memory: &M,
    range: core::ops::Range<usize>,
    offset: usize,
    dst: *mut U256,
) {
    let len = range.len();
    if offset >= len {
        write_u64_word(dst, 0);
        return;
    }
    let slice = memory.global_slice(range);
    let bytes: &[u8] = &slice;
    assert_eq!(
        bytes.len(),
        len,
        "MemoryTr::global_slice returned {} bytes for a {len}-byte range",
        bytes.len()
    );
    if len - offset >= 32 {
        crate::interpreter::words::read_u256_be_into(bytes, offset, dst);
    } else {
        crate::interpreter::words::read_u256_be_partial_into(bytes, offset, dst);
    }
}

/// Reads a 32-byte big-endian calldata word at `offset` into `dst`, borrowing
/// `interp.input.input()` strictly once.
///
/// # Safety
///
/// `dst` must be valid for writing a `U256` and must not alias calldata or memory buffers.
#[inline(always)]
unsafe fn read_calldata_word<W: InterpreterTypes>(
    interp: &Interpreter<W>,
    offset: usize,
    dst: *mut U256,
) {
    match interp.input.input() {
        CallInput::Bytes(bytes) => {
            let slice = bytes.as_ref();
            let len = slice.len();
            if offset >= len {
                write_u64_word(dst, 0);
            } else if len - offset >= 32 {
                crate::interpreter::words::read_u256_be_into(slice, offset, dst);
            } else {
                crate::interpreter::words::read_u256_be_partial_into(slice, offset, dst);
            }
        }
        CallInput::SharedBuffer(range) => {
            if let Some(mem_w) = W::Memory::memory_witness() {
                mem_w
                    .as_ref(&interp.memory)
                    .read_global_calldata(range.clone(), offset, dst);
            } else {
                read_calldata_shared_generic(&interp.memory, range.clone(), offset, dst);
            }
        }
    }
}

fn op_calldataload<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above; `ctx` is uniquely borrowed by `run_threaded`.
    unsafe {
        let top_ptr = sp.sub(1);
        let offset = u256_as_usize_saturated(&*top_ptr);
        read_calldata_word(&*ctx, offset, top_ptr);
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_calldatasize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, (*ctx).input.input().len() as u64);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_codesize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, (*ctx).bytecode.bytecode_len() as u64);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_returndatasize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    if unlikely(!unsafe { (*ctx).spec_id() }.is_enabled_in(SpecId::BYZANTIUM)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::NotActivated);
    }
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, (*ctx).return_data.buffer().len() as u64);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_pc<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ip` points one byte past the PC opcode; `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, ((*ctx).bytecode.pc_of(ip) - 1) as u64);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_msize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ctx` is uniquely borrowed; `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, (*ctx).memory.size() as u64);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_gas<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, BASE_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp < stack_end`.
    let sp = unsafe {
        write_u64_word(sp, gas);
        sp.add(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_mload<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    let top_ptr = unsafe { sp.sub(1) };
    // SAFETY: `top_ptr` points at an initialized stack word.
    let limbs = unsafe { (*top_ptr).as_limbs() };
    if unlikely((limbs[0] > usize::MAX as u64) | ((limbs[1] | limbs[2] | limbs[3]) != 0)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::InvalidOperandOOG);
    }
    let offset = limbs[0] as usize;
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    let fits = unsafe {
        let interp = &*ctx;
        crate::interpreter::memory_fits_word(&interp.gas, &interp.memory, offset)
    };
    if unlikely(!fits) {
        tail_call!(op_mload_resize::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`; `top_ptr` is valid.
    unsafe {
        let val = (*ctx).memory.get_u256(offset);
        top_ptr.write(val);
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mload_resize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked `sp > stack_base` and `offset` fits in `usize`; `ctx` and
    // `HostGuard` remain live, and `resize_memory` never mutates `interp.stack`.
    let new_gas = unsafe {
        let top_ptr = sp.sub(1);
        let offset = (*top_ptr).as_limbs()[0] as usize;
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, sp);
        interp.gas.set_remaining(gas);
        let gas_params = (*interp.host.as_ptr::<H>()).gas_params();
        if !interp.resize_memory(gas_params, offset, 32) {
            return halt_return!();
        }
        let val = interp.memory.get_u256(offset);
        let new_gas = interp.gas.remaining();
        top_ptr.write(val);
        new_gas
    };
    dispatch_next!(ip, ctx, tbl, sp, new_gas, stack_base, stack_end)
}

fn op_mstore<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (new_sp, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let limbs = unsafe { (*sp.sub(1)).as_limbs() };
    if unlikely((limbs[0] > usize::MAX as u64) | ((limbs[1] | limbs[2] | limbs[3]) != 0)) {
        // Matches stock `memory::mstore`: pops 2 items before halting `InvalidOperandOOG`.
        return halt_result_threaded(ctx, new_sp, gas, InstructionResult::InvalidOperandOOG);
    }
    let offset = limbs[0] as usize;
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`.
    let fits = unsafe {
        let interp = &*ctx;
        crate::interpreter::memory_fits_word(&interp.gas, &interp.memory, offset)
    };
    if unlikely(!fits) {
        tail_call!(op_mstore_resize::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `new_sp` points at the value word; `ctx` is uniquely borrowed by `run_threaded`.
    unsafe {
        store_u256_checked(&mut (*ctx).memory, offset, &*new_sp);
    }
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mstore_resize_cold<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked at least 2 words below `sp` and `offset` fits in `usize`;
    // `ctx` and `HostGuard` remain live, and `resize_memory` never mutates `interp.stack`.
    let (new_sp, new_gas) = unsafe {
        let offset = (*sp.sub(1)).as_limbs()[0] as usize;
        let new_sp = sp.sub(2);
        let val = new_sp.read();
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, new_sp);
        interp.gas.set_remaining(gas);
        let gas_params = (*interp.host.as_ptr::<H>()).gas_params();
        if !interp.resize_memory(gas_params, offset, 32) {
            return halt_return!();
        }
        store_u256_checked(&mut interp.memory, offset, &val);
        (new_sp, interp.gas.remaining())
    };
    dispatch_next!(ip, ctx, tbl, new_sp, new_gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mstore_resize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked at least 2 words below `sp`, `offset` fits in `usize`,
    // `memory_fits_word` returned `false`, and `ctx`/`HostGuard` remain live.
    let fast_res: Option<(*mut U256, u64)> = unsafe {
        let offset = (*sp.sub(1)).as_limbs()[0] as usize;
        // `(offset as u64) >> 36 == 0 && (offset as isize) >= 0` guarantees `offset + 31`
        // cannot overflow on any pointer width, `new_words <= (1 << 31) + 1`, `new_words^2 < u64::MAX`,
        // and (because `memory_fits_word` was false) `new_words > old_words`.
        if ((offset as u64) >> 36) == 0 && (offset as isize) >= 0 {
            if let Some(mem_w) = W::Memory::memory_witness() {
                let new_words = ((offset + 31) >> 5) + 1;
                #[cfg(not(feature = "memory_limit"))]
                debug_assert!(new_words > (*ctx).gas.memory().words_num);
                let gas_table = (*(*ctx).host.as_ptr::<H>()).gas_params();
                let linear = gas_table.get(context_interface::cfg::GasId::memory_linear_cost());
                let quad =
                    gas_table.get(context_interface::cfg::GasId::memory_quadratic_reduction());
                if linear == 3 && quad == 512 {
                    let w = new_words as u64;
                    let new_cost = (w << 1) + w + ((w * w) >> 9);
                    let old_cost = (*ctx).gas.memory().expansion_cost;
                    if let Some(delta) = new_cost.checked_sub(old_cost) {
                        if gas >= delta {
                            if let Some(new_size) = new_words.checked_mul(32) {
                                let new_sp = sp.sub(2);
                                if mem_w
                                    .as_mut(&mut (*ctx).memory)
                                    .try_expand_and_set_u256(offset, new_size, &*new_sp)
                                {
                                    let mem_gas = (*ctx).gas.memory_mut();
                                    mem_gas.words_num = new_words;
                                    mem_gas.expansion_cost = new_cost;
                                    Some((new_sp, gas - delta))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some((new_sp, new_gas)) = fast_res {
        dispatch_next!(ip, ctx, tbl, new_sp, new_gas, stack_base, stack_end);
    }
    tail_call!(op_mstore_resize_cold::<W, H>(
        ip, ctx, tbl, sp, gas, stack_base, stack_end
    ))
}

fn op_mstore8<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (new_sp, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let limbs = unsafe { (*sp.sub(1)).as_limbs() };
    if unlikely((limbs[0] > usize::MAX as u64) | ((limbs[1] | limbs[2] | limbs[3]) != 0)) {
        return halt_result_threaded(ctx, new_sp, gas, InstructionResult::InvalidOperandOOG);
    }
    let offset = limbs[0] as usize;
    // SAFETY: `ctx` is uniquely borrowed by `run_threaded`.
    let fits = unsafe {
        let interp = &*ctx;
        crate::interpreter::memory_fits_byte(&interp.gas, &interp.memory, offset)
    };
    if unlikely(!fits) {
        tail_call!(op_mstore8_resize::<W, H>(
            ip, ctx, tbl, sp, gas, stack_base, stack_end
        ));
    }
    // SAFETY: `new_sp` points at the value word; `ctx` is uniquely borrowed by `run_threaded`.
    unsafe {
        let byte = (*new_sp).as_limbs()[0] as u8;
        store_byte_in_bounds(&mut (*ctx).memory, offset, byte);
    }
    dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

#[cold]
#[inline(never)]
fn op_mstore8_resize<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: caller checked at least 2 words below `sp` and `offset` fits in `usize`;
    // `ctx` and `HostGuard` remain live, and `resize_memory` never mutates `interp.stack`.
    let (new_sp, new_gas) = unsafe {
        let offset = (*sp.sub(1)).as_limbs()[0] as usize;
        let new_sp = sp.sub(2);
        let byte = (*new_sp).as_limbs()[0] as u8;
        let interp = &mut *ctx;
        flush_stack_top(&mut interp.stack, new_sp);
        interp.gas.set_remaining(gas);
        let gas_params = (*interp.host.as_ptr::<H>()).gas_params();
        if !interp.resize_memory(gas_params, offset, 1) {
            return halt_return!();
        }
        store_byte_in_bounds(&mut interp.memory, offset, byte);
        (new_sp, interp.gas.remaining())
    };
    dispatch_next!(ip, ctx, tbl, new_sp, new_gas, stack_base, stack_end)
}

#[inline(always)]
fn u256_as_usize_saturated(word: &U256) -> usize {
    let limbs = word.as_limbs();
    if (limbs[1] | limbs[2] | limbs[3]) != 0 || limbs[0] > usize::MAX as u64 {
        usize::MAX
    } else {
        limbs[0] as usize
    }
}

fn op_jump<W: InterpreterTypes, H: Host + ?Sized>(
    _ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, MID_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    let sp = unsafe { sp.sub(1) };
    // SAFETY: `sp` points at the popped target word.
    let target = u256_as_usize_saturated(unsafe { &*sp });
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    let bc = unsafe { &mut (*ctx).bytecode };
    if unlikely(!bc.is_valid_legacy_jump(target)) {
        return halt_result_threaded(ctx, sp, gas, InstructionResult::InvalidJump);
    }
    // Every valid legacy jump target is a stock JUMPDEST (verified by `matches_threaded`).
    // Charging JUMPDEST's 1 gas inline skips one dispatch while preserving exact OOG order.
    let gas = charge_static_gas!(gas, DEST_COST, ctx, sp);
    // SAFETY: `target` is a valid JUMPDEST in padded bytecode, so `+ 1` is in bounds.
    let next_ip = unsafe { bc.jump_target(target).add(1) };
    dispatch_next!(next_ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

fn op_jumpi<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, HIGH_COST, ctx, sp);
    let (new_sp, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let (target_word, cond_nonzero) = unsafe { (sp.sub(1).read(), !(*new_sp).is_zero()) };
    if !cond_nonzero {
        dispatch_next!(ip, ctx, tbl, new_sp, gas, stack_base, stack_end);
    }
    let target = u256_as_usize_saturated(&target_word);
    // SAFETY: `ctx` is uniquely borrowed by `run_plain`.
    let bc = unsafe { &mut (*ctx).bytecode };
    if unlikely(!bc.is_valid_legacy_jump(target)) {
        return halt_result_threaded(ctx, new_sp, gas, InstructionResult::InvalidJump);
    }
    let gas = charge_static_gas!(gas, DEST_COST, ctx, new_sp);
    // SAFETY: `target` is a valid JUMPDEST in padded bytecode, so `+ 1` is in bounds.
    let next_ip = unsafe { bc.jump_target(target).add(1) };
    dispatch_next!(next_ip, ctx, tbl, new_sp, gas, stack_base, stack_end)
}

fn op_jumpdest<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, DEST_COST, ctx, sp);
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(not(feature = "push-jump-fusion"))]
fn op_iszero<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_base) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `sp > stack_base` checked above.
    unsafe {
        let top = sp.sub(1);
        write_u64_word(top, u64::from((*top).is_zero()));
    }
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(not(feature = "push-jump-fusion"))]
fn op_eq<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let res = bitwise::equal_word(&*sp.sub(1), &*dst);
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(not(feature = "push-jump-fusion"))]
fn op_lt<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let res = bitwise::less_word(&*sp.sub(1), &*dst);
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(not(feature = "push-jump-fusion"))]
fn op_gt<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: at least 2 initialized words sit below `sp`.
    let sp = unsafe {
        let res = bitwise::less_word(&*dst, &*sp.sub(1));
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next!(ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(feature = "push-jump-fusion")]
#[inline(always)]
fn finish_cond_jump_threaded<
    const FALLTHROUGH_COST: u64,
    const TAKEN_COST: u64,
    W: InterpreterTypes,
>(
    ctx: *mut Interpreter<W>,
    push2_imm_ip: Ip,
    fallthrough_ip: Ip,
    gas: u64,
    taken: bool,
) -> Option<(Ip, u64)> {
    if taken {
        // SAFETY: caller verified PUSH2 precedes `push2_imm_ip`; `ctx` is uniquely borrowed.
        let (offset, bc) = unsafe {
            (
                ((*push2_imm_ip as usize) << 8) | (*push2_imm_ip.add(1) as usize),
                &mut (*ctx).bytecode,
            )
        };
        if unlikely(!bc.is_valid_legacy_jump(offset)) || unlikely(gas < TAKEN_COST) {
            return None;
        }
        // SAFETY: `offset` is a valid JUMPDEST in padded bytecode, so `+ 1` is in bounds.
        Some((unsafe { bc.jump_target(offset).add(1) }, gas - TAKEN_COST))
    } else if unlikely(gas < FALLTHROUGH_COST) {
        None
    } else {
        Some((fallthrough_ip, gas - FALLTHROUGH_COST))
    }
}

#[cfg(feature = "push-jump-fusion")]
fn op_fusion_push2<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: `ip..ip+2` are PUSH2 immediates and one more byte follows in padded bytecode.
    let next_op = unsafe { *ip.add(2) };
    let diff = next_op.wrapping_sub(JUMP);
    if diff <= 1 {
        if diff == 0 {
            if !unlikely(sp == stack_end) {
                // SAFETY: `ip..ip+2` are PUSH2 immediates; `ctx` is uniquely borrowed.
                let (offset, bc) = unsafe {
                    (
                        ((*ip as usize) << 8) | (*ip.add(1) as usize),
                        &mut (*ctx).bytecode,
                    )
                };
                const COST: u64 = VERYLOW_COST + MID_COST + DEST_COST;
                if bc.is_valid_legacy_jump(offset) && !unlikely(gas < COST) {
                    // SAFETY: valid JUMPDEST in padded bytecode has at least one byte after it.
                    let next_ip = unsafe { bc.jump_target(offset).add(1) };
                    dispatch_next!(next_ip, ctx, tbl, sp, gas - COST, stack_base, stack_end);
                }
            }
        } else if !unlikely(sp == stack_end) && !unlikely(sp == stack_base) {
            // SAFETY: `sp > stack_base` checked above; `ip.add(2)` is JUMPI (not STOP), so `ip.add(3)` is in bounds.
            let (taken, fallthrough_ip) = unsafe { (!(*sp.sub(1)).is_zero(), ip.add(3)) };
            if let Some((next_ip, new_gas)) = finish_cond_jump_threaded::<
                { VERYLOW_COST + HIGH_COST },
                { VERYLOW_COST + HIGH_COST + DEST_COST },
                W,
            >(ctx, ip, fallthrough_ip, gas, taken)
            {
                // SAFETY: `sp > stack_base` checked above.
                let sp = unsafe { sp.sub(1) };
                dispatch_next!(next_ip, ctx, tbl, sp, new_gas, stack_base, stack_end);
            }
        }
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ip..ip+2` are PUSH2 immediates; `sp < stack_end`.
    let (next_ip, sp) = unsafe {
        crate::interpreter::words::write_be_immediate::<2>(ip, sp);
        (ip.add(2), sp.add(1))
    };
    dispatch_next_with_op!(next_op, next_ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(feature = "push-jump-fusion")]
fn op_fusion_push4<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    // SAFETY: `ip..ip+4` are PUSH4 immediates and `ip+4` is in padded bytecode.
    let cmp_op = unsafe { *ip.add(4) };
    if (cmp_op == EQ || cmp_op == LT || cmp_op == GT)
        // SAFETY: `cmp_op` is not STOP, so `ip+5` is in bounds; if PUSH2, `ip+8` is too.
        && unsafe { *ip.add(5) == PUSH2 && *ip.add(8) == JUMPI }
        && !unlikely(sp == stack_end)
        && !unlikely(sp == stack_base)
    {
        // SAFETY: `ip..ip+4` are PUSH4 immediates; `sp > stack_base`; `ip+5` is PUSH2 and
        // `ip+8` is JUMPI (not STOP), so `ip+9` is in bounds.
        let (taken, push2_imm_ip, fallthrough_ip) = unsafe {
            let sel = ((*ip as u64) << 24)
                | ((*ip.add(1) as u64) << 16)
                | ((*ip.add(2) as u64) << 8)
                | (*ip.add(3) as u64);
            let l = (*sp.sub(1)).as_limbs();
            let hi_zero = (l[1] | l[2] | l[3]) == 0;
            let taken = if cmp_op == EQ {
                hi_zero && l[0] == sel
            } else if cmp_op == LT {
                !hi_zero || sel < l[0]
            } else {
                hi_zero && sel > l[0]
            };
            (taken, ip.add(6), ip.add(9))
        };
        if let Some((next_ip, new_gas)) = finish_cond_jump_threaded::<
            { VERYLOW_COST + VERYLOW_COST + VERYLOW_COST + HIGH_COST },
            { VERYLOW_COST + VERYLOW_COST + VERYLOW_COST + HIGH_COST + DEST_COST },
            W,
        >(ctx, push2_imm_ip, fallthrough_ip, gas, taken)
        {
            // SAFETY: `sp > stack_base` checked above.
            let sp = unsafe { sp.sub(1) };
            dispatch_next!(next_ip, ctx, tbl, sp, new_gas, stack_base, stack_end);
        }
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(sp == stack_end) {
        return halt_overflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `ip..ip+4` are PUSH4 immediates; `sp < stack_end`.
    let (next_ip, sp) = unsafe {
        crate::interpreter::words::write_be_immediate::<4>(ip, sp);
        (ip.add(4), sp.add(1))
    };
    dispatch_next_with_op!(cmp_op, next_ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(feature = "push-jump-fusion")]
fn op_fusion_test_jump<const EQUAL: bool, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let (dst, underflow) = if EQUAL {
        check_stack_items(sp, stack_base, 2)
    } else {
        (sp.wrapping_sub(1), sp == stack_base)
    };
    // SAFETY: ISZERO/EQ is not STOP so `*ip` is in bounds; if PUSH2, `ip+3` is too.
    let next_op = unsafe { *ip };
    if next_op == PUSH2
        && unsafe { *ip.add(3) == JUMPI }
        && !unlikely(sp == stack_end)
        && !unlikely(underflow)
    {
        // SAFETY: `!underflow` guarantees `1` or `2` initialized words sit below `sp`;
        // `ip` is PUSH2 and `ip+3` is JUMPI (not STOP), so `ip+4` is in bounds.
        let (taken, push2_imm_ip, fallthrough_ip) = unsafe {
            let top = &*sp.sub(1);
            let taken = if EQUAL {
                bitwise::equal_word(top, &*dst)
            } else {
                top.is_zero()
            };
            (taken, ip.add(1), ip.add(4))
        };
        if let Some((next_ip, new_gas)) = finish_cond_jump_threaded::<
            { VERYLOW_COST + VERYLOW_COST + HIGH_COST },
            { VERYLOW_COST + VERYLOW_COST + HIGH_COST + DEST_COST },
            W,
        >(ctx, push2_imm_ip, fallthrough_ip, gas, taken)
        {
            dispatch_next!(next_ip, ctx, tbl, dst, new_gas, stack_base, stack_end);
        }
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    let sp = if EQUAL {
        // SAFETY: `!underflow` verified at least 2 words below `sp`.
        unsafe {
            let res = bitwise::equal_word(&*sp.sub(1), &*dst);
            write_u64_word(dst, u64::from(res));
            sp.sub(1)
        }
    } else {
        // SAFETY: `!underflow` verified `sp > stack_base`.
        unsafe {
            write_u64_word(dst, u64::from((*dst).is_zero()));
            sp
        }
    };
    dispatch_next_with_op!(next_op, ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(feature = "push-jump-fusion")]
fn op_fusion_cmp_jump<const GREATER: bool, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    ctx: *mut Interpreter<W>,
    tbl: *const InstructionTable<W, H>,
    sp: *mut U256,
    gas: u64,
    stack_base: *mut U256,
    stack_end: *mut U256,
) -> ThreadedRet {
    let (dst, underflow) = check_stack_items(sp, stack_base, 2);
    // SAFETY: LT/GT is not STOP so `*ip` is in bounds; if PUSH2, `ip+3` is too.
    let next_op = unsafe { *ip };
    if next_op == PUSH2
        && unsafe { *ip.add(3) == JUMPI }
        && !unlikely(sp == stack_end)
        && !unlikely(underflow)
    {
        // SAFETY: `!underflow` guarantees at least 2 words below `sp`; `ip` is PUSH2 and
        // `ip+3` is JUMPI (not STOP), so `ip+4` is in bounds.
        let (taken, push2_imm_ip, fallthrough_ip) = unsafe {
            let top = &*sp.sub(1);
            let second = &*dst;
            let taken = if GREATER {
                bitwise::less_word(second, top)
            } else {
                bitwise::less_word(top, second)
            };
            (taken, ip.add(1), ip.add(4))
        };
        if let Some((next_ip, new_gas)) = finish_cond_jump_threaded::<
            { VERYLOW_COST + VERYLOW_COST + HIGH_COST },
            { VERYLOW_COST + VERYLOW_COST + HIGH_COST + DEST_COST },
            W,
        >(ctx, push2_imm_ip, fallthrough_ip, gas, taken)
        {
            dispatch_next!(next_ip, ctx, tbl, dst, new_gas, stack_base, stack_end);
        }
    }
    let gas = charge_static_gas!(gas, VERYLOW_COST, ctx, sp);
    if unlikely(underflow) {
        return halt_underflow_threaded(ctx, sp, gas);
    }
    // SAFETY: `!underflow` checked above.
    let sp = unsafe {
        let a = &*sp.sub(1);
        let res = if GREATER {
            bitwise::less_word(&*dst, a)
        } else {
            bitwise::less_word(a, &*dst)
        };
        write_u64_word(dst, u64::from(res));
        sp.sub(1)
    };
    dispatch_next_with_op!(next_op, ip, ctx, tbl, sp, gas, stack_base, stack_end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        host::DummyHost,
        instructions::instruction_table,
        interpreter::{EthInterpreter, ExtBytecode, InputsImpl, SharedMemory},
        interpreter_action::{FrameInput, InterpreterAction},
        interpreter_types::LoopControl,
        Gas,
    };
    use bytecode::Bytecode;
    use primitives::{Address, Bytes};
    use std::vec;
    use std::vec::Vec;

    fn assert_threaded_matches_step_full(
        code: &[u8],
        stack: &[U256],
        gas: u64,
        spec: SpecId,
        inputs: InputsImpl,
        mem_builder: impl Fn() -> SharedMemory,
        table: &InstructionTable<EthInterpreter, DummyHost>,
    ) -> (InterpreterAction, Interpreter<EthInterpreter>) {
        let build = || {
            let mut interp = Interpreter::<EthInterpreter>::new(
                mem_builder(),
                ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                inputs.clone(),
                false,
                spec,
                gas,
            );
            for &v in stack {
                assert!(interp.stack.push(v));
            }
            interp.gas = Gas::new_with_regular_gas_and_reservoir(gas, 777);
            interp.gas.set_refund(-7);
            interp.gas.set_state_gas_spent(123);
            interp
        };

        let mut threaded = build();
        let mut reference = build();
        let mut host_t = DummyHost::new(spec);
        let mut host_r = DummyHost::new(spec);

        run_threaded(&mut threaded, table, &mut host_t);
        let threaded_action = threaded.take_next_action();

        let mut steps = 0usize;
        while reference.bytecode.is_not_end() {
            reference.step(table, &mut host_r);
            steps += 1;
            assert!(steps < 500, "reference stepped too long: code={code:x?}");
        }
        let ref_action = reference.take_next_action();

        assert_eq!(
            threaded_action,
            ref_action,
            "action mismatch: code={code:x?} depth={} gas={gas} spec={spec:?}",
            stack.len()
        );
        assert_eq!(
            threaded.gas,
            reference.gas,
            "gas mismatch: code={code:x?} depth={} gas={gas}",
            stack.len()
        );
        assert_eq!(
            threaded.stack.data(),
            reference.stack.data(),
            "stack mismatch: code={code:x?} depth={} gas={gas}",
            stack.len()
        );
        assert_eq!(
            &*threaded.memory.context_memory(),
            &*reference.memory.context_memory(),
            "memory mismatch: code={code:x?} depth={} gas={gas}",
            stack.len()
        );
        (threaded_action, threaded)
    }

    fn assert_parity(code: &[u8], stack: &[U256], gas: u64, spec: SpecId) {
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let _ = assert_threaded_matches_step_full(
            code,
            stack,
            gas,
            spec,
            InputsImpl::default(),
            SharedMemory::new,
            &table,
        );
    }

    #[test]
    fn threaded_oog_and_gas_observability() {
        let cases: &[(&[u8], &[U256])] = &[
            (&[POP, GAS, STOP], &[U256::from(1)]),
            (&[PUSH0, GAS, STOP], &[]),
            (&[PUSH1, 7, ADD, GAS, STOP], &[U256::from(3)]),
            (&[PUSH1, 7, SUB, GAS, STOP], &[U256::from(10)]),
            (&[PUSH1, 7, MUL, GAS, STOP], &[U256::from(9)]),
            (&[PUSH1, 0x0f, AND, GAS, STOP], &[U256::from(0xff)]),
            (&[PUSH1, 4, SHL, GAS, STOP], &[U256::from(0x12)]),
            (&[PUSH1, 4, SHR, GAS, STOP], &[U256::from(0x120)]),
            (&[PUSH1, 0, MLOAD, GAS, STOP], &[]),
            (&[PUSH1, 0, MSTORE, GAS, STOP], &[U256::from(0xab)]),
            (&[PUSH1, 0x2a, PUSH1, 0, MSTORE, GAS, STOP], &[]),
            (&[PUSH1, 0x2a, PUSH1, 0x10, POP, GAS, STOP], &[]),
            (&[PUSH1, 5, DUP1, GAS, STOP], &[]),
            (&[PUSH1, 5, DUP2, GAS, STOP], &[U256::from(9)]),
            (
                &[PUSH1, 5, DUP3, GAS, STOP],
                &[U256::from(8), U256::from(9)],
            ),
            (&[PUSH1, 5, SWAP1, GAS, STOP], &[U256::from(9)]),
            (
                &[PUSH1, 5, SWAP2, GAS, STOP],
                &[U256::from(8), U256::from(9)],
            ),
            (&[PUSH1, 4, JUMP, GAS, JUMPDEST, GAS, STOP], &[]),
            (
                &[PUSH1, 5, JUMPI, GAS, STOP, JUMPDEST, GAS, STOP],
                &[U256::from(1)],
            ),
            (
                &[PUSH1, 5, JUMPI, GAS, STOP, JUMPDEST, GAS, STOP],
                &[U256::ZERO],
            ),
            (
                &[PUSH1, 9, PUSH2, 0, 7, JUMP, GAS, JUMPDEST, GAS, STOP],
                &[],
            ),
            (
                &[
                    PUSH1, 7, EQ, PUSH2, 0, 9, JUMPI, GAS, STOP, JUMPDEST, GAS, STOP,
                ],
                &[U256::from(7)],
            ),
            (
                &[
                    PUSH1, 7, LT, PUSH2, 0, 9, JUMPI, GAS, STOP, JUMPDEST, GAS, STOP,
                ],
                &[U256::from(9)],
            ),
            (
                &[
                    PUSH1, 7, GT, PUSH2, 0, 9, JUMPI, GAS, STOP, JUMPDEST, GAS, STOP,
                ],
                &[U256::from(3)],
            ),
            (&[PUSH2, 0, 5, JUMP, GAS, JUMPDEST, GAS, STOP], &[]),
            (
                &[
                    PUSH4, 0xde, 0xad, 0xbe, 0xef, EQ, PUSH2, 0, 12, JUMPI, GAS, STOP, JUMPDEST,
                    GAS, STOP,
                ],
                &[U256::from(0xdead_beef_u64)],
            ),
            (
                &[
                    PUSH20, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, AND, GAS, STOP,
                ],
                &[U256::MAX],
            ),
            (&[MSTORE8, GAS, STOP], &[U256::from(0x7f), U256::ZERO]),
            (&[KECCAK256, GAS, STOP], &[U256::from(32), U256::ZERO]),
        ];
        for &(code, stack) in cases {
            for gas in 0..=45 {
                assert_parity(code, stack, gas, SpecId::OSAKA);
            }
        }
    }

    #[test]
    fn threaded_stack_overflow_and_underflow_at_boundaries() {
        let one_slot_pushers: &[&[u8]] = &[
            &[PUSH0, STOP],
            &[PUSH1, 1, STOP],
            &[
                PUSH32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 1, STOP,
            ],
            &[
                PUSH20, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, STOP,
            ],
            &[
                PUSH20, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, AND, STOP,
            ],
            &[DUP1, STOP],
            &[DUP16, STOP],
            &[ADDRESS, STOP],
            &[CALLER, STOP],
            &[CALLVALUE, STOP],
            &[CALLDATASIZE, STOP],
            &[CODESIZE, STOP],
            &[RETURNDATASIZE, STOP],
            &[PC, STOP],
            &[MSIZE, STOP],
            &[GAS, STOP],
            &[TIMESTAMP, STOP],
            &[PUSH1, 1, ADD, STOP],
            &[PUSH1, 1, SUB, STOP],
            &[PUSH1, 1, MUL, STOP],
            &[PUSH1, 1, AND, STOP],
            &[PUSH1, 1, SHL, STOP],
            &[PUSH1, 1, SHR, STOP],
            &[PUSH1, 0, CALLDATALOAD, STOP],
            &[PUSH1, 0, MLOAD, STOP],
            &[PUSH1, 0, MSTORE, STOP],
            &[PUSH1, 1, SWAP1, STOP],
            &[PUSH1, 1, SWAP2, STOP],
            &[PUSH1, 4, JUMP, STOP, JUMPDEST, STOP],
            &[PUSH1, 4, JUMPI, STOP, JUMPDEST, STOP],
            &[PUSH1, 1, EQ, PUSH2, 0, 8, JUMPI, STOP, JUMPDEST, STOP],
            &[PUSH2, 0, 5, JUMP, STOP, JUMPDEST, STOP],
            &[ISZERO, PUSH2, 0, 6, JUMPI, STOP, JUMPDEST, STOP],
            &[EQ, PUSH2, 0, 6, JUMPI, STOP, JUMPDEST, STOP],
            &[LT, PUSH2, 0, 6, JUMPI, STOP, JUMPDEST, STOP],
            &[GT, PUSH2, 0, 6, JUMPI, STOP, JUMPDEST, STOP],
            &[PUSH1, 1, DUP1, STOP],
            &[PUSH1, 1, DUP2, STOP],
            &[PUSH1, 1, DUP3, STOP],
            &[PUSH1, 1, PUSH1, 2, STOP],
            &[PUSH1, 1, PUSH1, 0, MSTORE, STOP],
            &[PUSH1, 1, PUSH2, 0, 6, JUMP, JUMPDEST, STOP],
        ];
        for &code in one_slot_pushers {
            for depth in [1022, 1023, 1024] {
                let stack = vec![U256::from(1); depth];
                assert_parity(code, &stack, 50_000, SpecId::OSAKA);
            }
        }

        let underflow_ops: &[&[u8]] = &[
            &[POP, STOP],
            &[ISZERO, STOP],
            &[NOT, STOP],
            &[CLZ, STOP],
            &[MLOAD, STOP],
            &[CALLDATALOAD, STOP],
            &[JUMP, STOP],
            &[ADD, STOP],
            &[SUB, STOP],
            &[MUL, STOP],
            &[DIV, STOP],
            &[SDIV, STOP],
            &[MOD, STOP],
            &[SMOD, STOP],
            &[SIGNEXTEND, STOP],
            &[LT, STOP],
            &[GT, STOP],
            &[SLT, STOP],
            &[SGT, STOP],
            &[EQ, STOP],
            &[AND, STOP],
            &[OR, STOP],
            &[XOR, STOP],
            &[BYTE, STOP],
            &[SHL, STOP],
            &[SHR, STOP],
            &[SAR, STOP],
            &[MSTORE, STOP],
            &[MSTORE8, STOP],
            &[JUMPI, STOP],
            &[KECCAK256, STOP],
            &[ADDMOD, STOP],
            &[MULMOD, STOP],
            &[DUP1, STOP],
            &[DUP2, STOP],
            &[DUP16, STOP],
            &[SWAP1, STOP],
            &[SWAP2, STOP],
            &[SWAP16, STOP],
            &[PUSH1, 1, ADD, STOP],
            &[PUSH1, 1, SUB, STOP],
            &[PUSH1, 1, MUL, STOP],
            &[PUSH1, 1, AND, STOP],
            &[PUSH1, 1, SHL, STOP],
            &[PUSH1, 1, SHR, STOP],
            &[PUSH1, 0, MSTORE, STOP],
            &[PUSH1, 1, DUP2, STOP],
            &[PUSH1, 1, DUP3, STOP],
            &[PUSH1, 1, SWAP1, STOP],
            &[PUSH1, 1, SWAP2, STOP],
            &[PUSH1, 4, JUMPI, STOP, JUMPDEST, STOP],
            &[PUSH1, 1, EQ, PUSH2, 0, 8, JUMPI, STOP, JUMPDEST, STOP],
            &[
                PUSH20, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, AND, STOP,
            ],
        ];
        for &code in underflow_ops {
            for depth in [0, 1, 2, 15, 16] {
                let stack = vec![U256::from(1); depth];
                assert_parity(code, &stack, 50_000, SpecId::OSAKA);
            }
        }
    }

    #[test]
    fn threaded_invalid_jumpdest_and_jump_edges() {
        let cases: &[(&[u8], &[U256])] = &[
            // Target inside PUSH1 data (offset 6 is JUMPDEST byte inside PUSH1 immediate).
            (&[PUSH1, 6, JUMP, STOP, STOP, PUSH1, JUMPDEST, STOP], &[]),
            (
                &[PUSH1, 6, JUMPI, STOP, STOP, PUSH1, JUMPDEST, STOP],
                &[U256::from(1)],
            ),
            (&[PUSH1, 9, PUSH2, 0, 7, JUMP, PUSH1, JUMPDEST, STOP], &[]),
            (
                &[
                    PUSH1, 7, EQ, PUSH2, 0, 9, JUMPI, STOP, PUSH1, JUMPDEST, STOP,
                ],
                &[U256::from(7)],
            ),
            (&[PUSH1, 200, JUMP, STOP], &[]),
            (&[PUSH1, 3, JUMP, STOP], &[]),
            (&[PUSH1, 3, JUMP, JUMPDEST], &[]),
            (&[PUSH1, 3, JUMPI, JUMPDEST], &[U256::from(1)]),
            (&[JUMP, STOP], &[U256::MAX]),
            (&[JUMPI, STOP], &[U256::from(1), U256::MAX]),
            (&[JUMPI, STOP], &[U256::ZERO, U256::MAX]),
            // OOG specifically on the elided JUMPDEST (8 for JUMP, 1 for JUMPDEST).
            (&[JUMP, STOP, JUMPDEST, STOP], &[U256::from(2)]),
            (
                &[JUMPI, STOP, JUMPDEST, STOP],
                &[U256::from(1), U256::from(2)],
            ),
        ];
        for &(code, stack) in cases {
            for gas in [0, 8, 9, 10, 11, 12, 14, 15, 20, 100] {
                assert_parity(code, stack, gas, SpecId::OSAKA);
            }
        }
    }

    #[test]
    fn threaded_call_63_64_gas_forwarding() {
        let table = instruction_table::<EthInterpreter, DummyHost>();
        // Gas: PUSH1 1; ADD (6) + PUSH1 0; MSTORE (6 + 3 mem) + PUSH2 11; JUMP+JUMPDEST (12) + CALL (100) = 127.
        let code = [
            PUSH1, 1, ADD, PUSH1, 0, MSTORE, PUSH2, 0, 11, JUMP, STOP, JUMPDEST, CALL, STOP,
        ];
        let values = [
            U256::ZERO,
            U256::ZERO,
            U256::ZERO,
            U256::ZERO,
            U256::ZERO,
            U256::ZERO,
            U256::MAX,
            U256::from(41),
        ];
        for rem_before_63_64 in [0_u64, 1, 63, 64, 65, 127, 128, 1000] {
            let initial_gas = 127 + rem_before_63_64;
            let (action, interp) = assert_threaded_matches_step_full(
                &code,
                &values,
                initial_gas,
                SpecId::OSAKA,
                InputsImpl::default(),
                SharedMemory::new,
                &table,
            );
            let expected_forwarded = rem_before_63_64 - rem_before_63_64 / 64;
            match action {
                InterpreterAction::NewFrame(FrameInput::Call(call)) => {
                    assert_eq!(call.gas_limit, expected_forwarded);
                    assert_eq!(interp.gas.remaining(), rem_before_63_64 / 64);
                }
                other => panic!("expected Call frame, got {other:?}"),
            }
        }
    }

    #[test]
    fn threaded_unaligned_push_mload_mstore_calldataload() {
        let table = instruction_table::<EthInterpreter, DummyHost>();

        for n in 1usize..=32 {
            for pad in 0usize..8 {
                let mut code = vec![JUMPDEST; pad];
                code.push(PUSH1 + (n as u8) - 1);
                for i in 0..n {
                    code.push(((i * 37 + pad * 11 + n) as u8) | 1);
                }
                code.push(STOP);
                assert_parity(&code, &[], 10_000, SpecId::OSAKA);
            }
        }

        let mut ff_and = vec![PUSH20];
        ff_and.extend_from_slice(&[0xff; 20]);
        ff_and.extend_from_slice(&[AND, STOP]);
        let mut non_ff_and = ff_and.clone();
        non_ff_and[10] = 0xfe;
        for val in [
            U256::ZERO,
            U256::MAX,
            U256::from_limbs([0x11, 0x22, 0xdead_beef_1234_5678, 0x9999]),
        ] {
            assert_parity(&ff_and, &[val], 10_000, SpecId::OSAKA);
            assert_parity(&non_ff_and, &[val], 10_000, SpecId::OSAKA);
        }

        let mem_val = U256::from_be_bytes::<32>(core::array::from_fn(|i| (i as u8) * 5 + 3));
        for off in [0usize, 1, 7, 15, 31, 32, 33, 64, 96, 5000] {
            let mut code = vec![MSTORE, PUSH1, 0, MLOAD, STOP];
            assert_parity(&code, &[mem_val, U256::from(off)], 500_000, SpecId::OSAKA);
            code = vec![
                PUSH1,
                0x5a,
                PUSH1,
                (off & 0x7f) as u8,
                MSTORE,
                PUSH1,
                (off & 0x7f) as u8,
                MLOAD,
                STOP,
            ];
            assert_parity(&code, &[], 50_000, SpecId::OSAKA);
        }
        assert_parity(
            &[MSTORE, STOP],
            &[mem_val, U256::MAX],
            50_000,
            SpecId::OSAKA,
        );
        assert_parity(&[MLOAD, STOP], &[U256::MAX], 50_000, SpecId::OSAKA);
        assert_parity(
            &[MSTORE8, STOP],
            &[U256::from(0xab), U256::MAX],
            50_000,
            SpecId::OSAKA,
        );

        // Reused child memory: parent writes non-zero bytes, child frees them, next child
        // expands with aligned MSTORE at offset 64 (leaving gap [0..64) that must be zeroed).
        let make_reused_child = || {
            let mut root = SharedMemory::new();
            root.resize(128);
            root.set(0, &[0xee; 128]);
            let mut child = root.new_child_context();
            child.resize(128);
            child.set(0, &[0xcc; 128]);
            root.free_child_context();
            root.new_child_context()
        };
        let child_code = [
            MSTORE, PUSH1, 0, MLOAD, PUSH1, 32, MLOAD, PUSH1, 64, MLOAD, STOP,
        ];
        let _ = assert_threaded_matches_step_full(
            &child_code,
            &[mem_val, U256::from(64)],
            50_000,
            SpecId::OSAKA,
            InputsImpl::default(),
            make_reused_child,
            &table,
        );

        let calldata: Vec<u8> = (0u8..53)
            .map(|i| i.wrapping_mul(13).wrapping_add(7))
            .collect();
        let bytes_inputs = InputsImpl {
            target_address: Address::repeat_byte(0x11),
            caller_address: Address::repeat_byte(0x22),
            input: CallInput::Bytes(Bytes::from(calldata.clone())),
            call_value: U256::from(0x1234_5678u64),
            ..InputsImpl::default()
        };
        for off in [0usize, 1, 7, 20, 21, 32, 52, 53, 100] {
            let _ = assert_threaded_matches_step_full(
                &[CALLDATALOAD, STOP],
                &[U256::from(off)],
                50_000,
                SpecId::OSAKA,
                bytes_inputs.clone(),
                SharedMemory::new,
                &table,
            );
            let _ = assert_threaded_matches_step_full(
                &[PUSH1, off as u8, CALLDATALOAD, STOP],
                &[],
                50_000,
                SpecId::OSAKA,
                bytes_inputs.clone(),
                SharedMemory::new,
                &table,
            );
        }
        let _ = assert_threaded_matches_step_full(
            &[CALLDATALOAD, STOP],
            &[U256::MAX],
            50_000,
            SpecId::OSAKA,
            bytes_inputs,
            SharedMemory::new,
            &table,
        );
        let shared_inputs = InputsImpl {
            input: CallInput::SharedBuffer(5..5 + calldata.len()),
            ..InputsImpl::default()
        };
        let make_shared_mem = || {
            let mut m = SharedMemory::new();
            m.resize(96);
            m.set(5, &calldata);
            m.new_child_context()
        };
        for off in [0usize, 3, 21, 35, 53] {
            let _ = assert_threaded_matches_step_full(
                &[CALLDATALOAD, STOP],
                &[U256::from(off)],
                50_000,
                SpecId::OSAKA,
                shared_inputs.clone(),
                make_shared_mem,
                &table,
            );
            let _ = assert_threaded_matches_step_full(
                &[PUSH1, off as u8, CALLDATALOAD, STOP],
                &[],
                50_000,
                SpecId::OSAKA,
                shared_inputs.clone(),
                make_shared_mem,
                &table,
            );
        }
        let empty_sentinel_inputs = InputsImpl {
            input: CallInput::SharedBuffer(usize::MAX..usize::MAX),
            ..InputsImpl::default()
        };
        let _ = assert_threaded_matches_step_full(
            &[CALLDATALOAD, STOP],
            &[U256::ZERO],
            50_000,
            SpecId::OSAKA,
            empty_sentinel_inputs.clone(),
            SharedMemory::new,
            &table,
        );
        let _ = assert_threaded_matches_step_full(
            &[PUSH1, 0, CALLDATALOAD, STOP],
            &[],
            50_000,
            SpecId::OSAKA,
            empty_sentinel_inputs,
            SharedMemory::new,
            &table,
        );
    }

    #[test]
    fn threaded_arithmetic_bitwise_shifts_and_keccak() {
        let vals = [
            U256::ZERO,
            U256::from(1),
            U256::from(u64::MAX),
            U256::from_limbs([u64::MAX, u64::MAX, 0, 0]),
            U256::from_limbs([1, 2, 3, 0]),
            U256::from_limbs([
                0x0123_4567_89ab_cdef,
                0xfedc_ba98_7654_3210,
                0x8000,
                1u64 << 63,
            ]),
            U256::MAX,
        ];
        for op in [
            ADD, SUB, MUL, DIV, SDIV, MOD, SMOD, SLT, SGT, LT, GT, EQ, AND, OR, XOR,
        ] {
            for &a in &vals {
                for &b in &vals {
                    assert_parity(&[op, STOP], &[b, a], 50_000, SpecId::OSAKA);
                }
            }
        }
        for op in [ADD, SUB, MUL] {
            for &x in &vals {
                assert_parity(&[PUSH1, 0xff, op, STOP], &[x], 50_000, SpecId::OSAKA);
                assert_parity(&[PUSH1, 0x00, op, STOP], &[x], 50_000, SpecId::OSAKA);
            }
        }
        for op in [ADDMOD, MULMOD] {
            for &m in &[U256::ZERO, U256::from(1), U256::from(97), U256::MAX] {
                assert_parity(&[op, STOP], &[m, vals[5], vals[3]], 50_000, SpecId::OSAKA);
            }
        }
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let i256_min = U256::from(1) << 255;
        let neg_seven = U256::ZERO.wrapping_sub(U256::from(7));
        let neg_three = U256::ZERO.wrapping_sub(U256::from(3));
        let neg_two = U256::ZERO.wrapping_sub(U256::from(2));
        let neg_one = U256::MAX;
        let exact_arith: &[(&[u8], &[U256], U256)] = &[
            (&[DIV, STOP], &[U256::ZERO, U256::from(100)], U256::ZERO),
            (
                &[DIV, STOP],
                &[U256::from(7), U256::from(100)],
                U256::from(14),
            ),
            (
                &[DIV, STOP],
                &[U256::from(1) << 254, i256_min],
                U256::from(2),
            ),
            (&[SDIV, STOP], &[U256::ZERO, neg_seven], U256::ZERO),
            (&[SDIV, STOP], &[neg_one, i256_min], i256_min),
            (&[SDIV, STOP], &[U256::from(2), neg_seven], neg_three),
            (&[MOD, STOP], &[U256::ZERO, U256::from(100)], U256::ZERO),
            (
                &[MOD, STOP],
                &[U256::from(7), U256::from(100)],
                U256::from(2),
            ),
            (&[MOD, STOP], &[U256::from(97), U256::MAX], U256::from(60)),
            (&[SMOD, STOP], &[U256::ZERO, neg_seven], U256::ZERO),
            (&[SMOD, STOP], &[U256::from(2), neg_seven], neg_one),
            (&[SMOD, STOP], &[neg_two, U256::from(7)], U256::from(1)),
            (&[SMOD, STOP], &[neg_two, neg_seven], neg_one),
            (
                &[ADDMOD, STOP],
                &[U256::ZERO, U256::MAX, U256::MAX],
                U256::ZERO,
            ),
            (
                &[ADDMOD, STOP],
                &[U256::from(97), U256::MAX, U256::MAX],
                U256::from(23),
            ),
            (
                &[MULMOD, STOP],
                &[U256::ZERO, U256::MAX, U256::MAX],
                U256::ZERO,
            ),
            (
                &[MULMOD, STOP],
                &[U256::from(97), U256::MAX, U256::MAX],
                U256::from(11),
            ),
        ];
        for &(code, stack, expected) in exact_arith {
            let (act, interp) = assert_threaded_matches_step_full(
                code,
                stack,
                50_000,
                SpecId::OSAKA,
                InputsImpl::default(),
                SharedMemory::new,
                &table,
            );
            assert_eq!(act.instruction_result(), Some(InstructionResult::Stop));
            assert_eq!(
                interp.stack.data(),
                &[expected],
                "code={code:x?} stack={stack:?}"
            );
        }
        for e in [0u64, 1, 7, 8, 15, 24, 30, 31, 32, 100] {
            for &x in &[
                U256::from_limbs([0x80, 0, 0, 0]),
                U256::from_limbs([0x7f, 0x8000_0000_0000_0000, 0x80, 0]),
                vals[5],
            ] {
                assert_parity(
                    &[SIGNEXTEND, STOP],
                    &[x, U256::from(e)],
                    50_000,
                    SpecId::OSAKA,
                );
                assert_parity(&[BYTE, STOP], &[x, U256::from(e)], 50_000, SpecId::OSAKA);
            }
        }
        for &x in &vals {
            assert_parity(&[CLZ, STOP], &[x], 50_000, SpecId::OSAKA);
            assert_parity(&[NOT, STOP], &[x], 50_000, SpecId::OSAKA);
            assert_parity(&[ISZERO, STOP], &[x], 50_000, SpecId::OSAKA);
        }
        for shift in [0u64, 1, 7, 63, 64, 65, 127, 128, 191, 192, 255, 256, 1000] {
            for &x in &[vals[5], U256::from(1), U256::MAX] {
                for op in [SHL, SHR, SAR] {
                    assert_parity(&[op, STOP], &[x, U256::from(shift)], 50_000, SpecId::OSAKA);
                }
                if shift < 256 {
                    assert_parity(
                        &[PUSH1, shift as u8, SHL, STOP],
                        &[x],
                        50_000,
                        SpecId::OSAKA,
                    );
                    assert_parity(
                        &[PUSH1, shift as u8, SHR, STOP],
                        &[x],
                        50_000,
                        SpecId::OSAKA,
                    );
                }
            }
        }
        assert_parity(
            &[KECCAK256, STOP],
            &[U256::ZERO, U256::MAX],
            50_000,
            SpecId::OSAKA,
        );
        assert_parity(
            &[
                PUSH1, 0x42, PUSH1, 0, MSTORE, PUSH1, 32, PUSH1, 0, KECCAK256, STOP,
            ],
            &[],
            50_000,
            SpecId::OSAKA,
        );
        assert_parity(
            &[KECCAK256, STOP],
            &[U256::MAX, U256::ZERO],
            50_000,
            SpecId::OSAKA,
        );
        assert_parity(
            &[KECCAK256, STOP],
            &[U256::from(32), U256::MAX],
            50_000,
            SpecId::OSAKA,
        );
    }

    #[test]
    fn threaded_spec_gating_and_push1_push1_precedence() {
        assert_parity(&[PUSH0, STOP], &[], 50_000, SpecId::MERGE);
        assert_parity(
            &[SHL, STOP],
            &[U256::from(1), U256::from(2)],
            50_000,
            SpecId::BYZANTIUM,
        );
        assert_parity(
            &[SHR, STOP],
            &[U256::from(1), U256::from(2)],
            50_000,
            SpecId::BYZANTIUM,
        );
        assert_parity(
            &[SAR, STOP],
            &[U256::from(1), U256::from(2)],
            50_000,
            SpecId::BYZANTIUM,
        );
        assert_parity(
            &[PUSH1, 2, SHL, STOP],
            &[U256::from(1)],
            50_000,
            SpecId::BYZANTIUM,
        );
        assert_parity(
            &[PUSH1, 2, SHR, STOP],
            &[U256::from(1)],
            50_000,
            SpecId::BYZANTIUM,
        );
        assert_parity(
            &[RETURNDATASIZE, STOP],
            &[],
            50_000,
            SpecId::SPURIOUS_DRAGON,
        );
        assert_parity(&[CLZ, STOP], &[U256::from(1)], 50_000, SpecId::PRAGUE);

        assert_parity(&[PUSH1, 3, PUSH1, 4, STOP], &[], 50_000, SpecId::OSAKA);
        assert_parity(
            &[PUSH1, 3, PUSH1, 4, PUSH1, 5, STOP],
            &[],
            50_000,
            SpecId::OSAKA,
        );
        assert_parity(&[PUSH1, 3, PUSH1, 4, ADD, STOP], &[], 50_000, SpecId::OSAKA);
        assert_parity(&[PUSH1, 3, PUSH1, 4, SHL, STOP], &[], 50_000, SpecId::OSAKA);
        assert_parity(
            &[
                PUSH1, 9, PUSH1, 0, MSTORE, PUSH1, 7, PUSH1, 0, MSTORE, PUSH1, 0, MLOAD, STOP,
            ],
            &[],
            50_000,
            SpecId::OSAKA,
        );
    }

    fn custom_halt(_: Ip, ctx: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
        ctx.into_interpreter()
            .halt(InstructionResult::InvalidFEOpcode)
    }

    fn custom_bump_gas(ip: Ip, ctx: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
        ctx.into_interpreter().gas.set_remaining(u64::MAX - 5);
        ip
    }

    fn custom_invalidate_stack(
        ip: Ip,
        ctx: InstructionContext<'_, DummyHost, EthInterpreter>,
    ) -> Ip {
        *ctx.into_interpreter().stack = crate::Stack::invalid();
        ip
    }

    #[cfg(feature = "push-jump-fusion")]
    #[test]
    fn push32_products_and_sums() {
        let mut code = vec![PUSH32];
        code.extend([0xff; 32]);
        code.extend([DUP2, MUL, PUSH32]);
        code.extend([0; 31]);
        code.extend([3, DUP3, MUL, ADD, PUSH32]);
        code.extend([0; 31]);
        code.extend([2, DUP2, MUL, ADD, PC, GAS, STOP]);
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let (_, interp) = assert_threaded_matches_step_full(
            &code,
            &[U256::MAX],
            50,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &table,
        );
        assert_eq!(
            interp.stack.data(),
            &[
                U256::MAX,
                U256::MAX - U256::from(5),
                U256::from(107),
                U256::from(7)
            ]
        );
        for gas in [2, 5, 10, 24, 25, 38, u64::MAX] {
            assert_parity(&code, &[U256::MAX], gas, SpecId::OSAKA);
        }
        assert_parity(&code, &vec![U256::ZERO; 1022], 50, SpecId::OSAKA);
        code.truncate(35);
        assert_parity(&code, &[U256::MAX], 11, SpecId::OSAKA);
    }

    #[cfg(feature = "push-jump-fusion")]
    #[test]
    fn push32_custom_dup() {
        let mut code = vec![PUSH32];
        code.extend([0xff; 32]);
        code.extend([DUP16, MUL, ADD, STOP]);
        let stack = [U256::from(3); 15];
        assert_parity(&code, &stack, 14, SpecId::OSAKA);
        assert_parity(&code, &stack[1..], 14, SpecId::OSAKA);
        let mut table = instruction_table::<EthInterpreter, DummyHost>();
        table[DUP16 as usize] = Instruction::new(custom_halt);
        let (action, _) = assert_threaded_matches_step_full(
            &code,
            &stack,
            14,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &table,
        );
        assert_eq!(
            action.instruction_result(),
            Some(InstructionResult::InvalidFEOpcode)
        );
    }

    #[test]
    fn threaded_custom_table_and_high_gas() {
        let mut custom_not = instruction_table::<EthInterpreter, DummyHost>();
        custom_not[NOT as usize] = Instruction::new(custom_halt);
        assert!(matches_threaded(&custom_not));
        let (act, _) = assert_threaded_matches_step_full(
            &[PUSH1, 1, NOT, STOP],
            &[],
            10_000,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &custom_not,
        );
        assert_eq!(
            act.instruction_result(),
            Some(InstructionResult::InvalidFEOpcode)
        );

        #[cfg(feature = "push-jump-fusion")]
        let gated_slots: &[u8] = &[
            PUSH2,
            PUSH4,
            JUMP,
            JUMPI,
            JUMPDEST,
            ISZERO,
            EQ,
            LT,
            GT,
            ADD,
            MUL,
            SUB,
            AND,
            SHL,
            SHR,
            CALLDATALOAD,
            MLOAD,
            MSTORE,
            PUSH1,
            DUP1,
            DUP2,
            DUP3,
            SWAP1,
            SWAP2,
        ];
        #[cfg(not(feature = "push-jump-fusion"))]
        let gated_slots: &[u8] = &[JUMPDEST];
        for &op in gated_slots {
            let mut tbl = instruction_table::<EthInterpreter, DummyHost>();
            tbl[op as usize] = Instruction::new(custom_halt);
            assert!(
                !matches_threaded(&tbl),
                "overriding gated slot {op:#x} must disable threaded fusions"
            );
            let (act, _) = assert_threaded_matches_step_full(
                &[PUSH1, 1, ADD, STOP],
                &[U256::from(2)],
                10_000,
                SpecId::OSAKA,
                InputsImpl::default(),
                SharedMemory::new,
                &tbl,
            );
            let expected = if op == PUSH1 || op == ADD {
                InstructionResult::InvalidFEOpcode
            } else {
                InstructionResult::Stop
            };
            assert_eq!(act.instruction_result(), Some(expected), "op={op:#x}");
        }

        let table = instruction_table::<EthInterpreter, DummyHost>();
        let (act, high_gas) = assert_threaded_matches_step_full(
            &[PUSH1, 1, ADD, STOP],
            &[U256::from(41)],
            u64::MAX - 10,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &table,
        );
        assert_eq!(act.instruction_result(), Some(InstructionResult::Stop));
        assert_eq!(high_gas.gas.remaining(), u64::MAX - 16);
        assert_eq!(high_gas.stack.data(), &[U256::from(42)]);

        let mut bump_tbl = instruction_table::<EthInterpreter, DummyHost>();
        bump_tbl[XOR as usize] = Instruction::new(custom_bump_gas);
        assert!(matches_threaded(&bump_tbl));
        let (act, bumped) = assert_threaded_matches_step_full(
            &[XOR, PUSH1, 9, STOP],
            &[],
            1_000,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &bump_tbl,
        );
        assert_eq!(act.instruction_result(), Some(InstructionResult::Stop));
        assert_eq!(bumped.gas.remaining(), u64::MAX - 8);
        assert_eq!(bumped.stack.data(), &[U256::from(9)]);

        let mut invalid_stack_tbl = instruction_table::<EthInterpreter, DummyHost>();
        invalid_stack_tbl[XOR as usize] = Instruction::new(custom_invalidate_stack);
        assert!(matches_threaded(&invalid_stack_tbl));
        let (act, _) = assert_threaded_matches_step_full(
            &[XOR, PUSH1, 9, STOP],
            &[],
            1_000,
            SpecId::OSAKA,
            InputsImpl::default(),
            SharedMemory::new,
            &invalid_stack_tbl,
        );
        assert_eq!(
            act.instruction_result(),
            Some(InstructionResult::StackOverflow)
        );
    }

    #[test]
    fn threaded_and_plain_memory_sign_bit_guard_rejects_usize_max() {
        let sentinel = U256::from_be_bytes::<32>(core::array::from_fn(|i| {
            (i as u8).wrapping_mul(11).wrapping_add(5)
        }));
        let sentinel_bytes = sentinel.to_be_bytes::<32>();
        let overwrite = U256::from(0xdead_beef_u64);
        let table = instruction_table::<EthInterpreter, DummyHost>();

        for offset in [U256::from(usize::MAX), U256::from(usize::MAX - 30)] {
            for (code, stack) in [
                (&[MLOAD, STOP][..], vec![offset]),
                (&[MSTORE, STOP][..], vec![overwrite, offset]),
            ] {
                let make_seeded = || {
                    let mut interp = Interpreter::<EthInterpreter>::new(
                        SharedMemory::new(),
                        ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                        InputsImpl::default(),
                        false,
                        SpecId::OSAKA,
                        50_000,
                    );
                    interp.memory.resize(32);
                    interp.memory.set_u256(0, sentinel);
                    let _ = interp.gas.memory_mut().set_words_num(1, 3);
                    for &v in &stack {
                        assert!(interp.stack.push(v));
                    }
                    interp
                };

                let mut threaded = make_seeded();
                run_threaded(&mut threaded, &table, &mut DummyHost::new(SpecId::OSAKA));
                assert_eq!(
                    threaded.take_next_action().instruction_result(),
                    Some(InstructionResult::MemoryOOG)
                );
                assert_eq!(threaded.memory.len(), 32);
                assert_eq!(&*threaded.memory.context_memory(), &sentinel_bytes);

                let mut plain = make_seeded();
                let plain_act = plain.run_plain(&table, &mut DummyHost::new(SpecId::OSAKA));
                assert_eq!(
                    plain_act.instruction_result(),
                    Some(InstructionResult::MemoryOOG)
                );
                assert_eq!(plain.memory.len(), 32);
                assert_eq!(&*plain.memory.context_memory(), &sentinel_bytes);

                let mut stepped = make_seeded();
                let mut host = DummyHost::new(SpecId::OSAKA);
                while stepped.bytecode.is_not_end() {
                    stepped.step(&table, &mut host);
                }
                assert_eq!(
                    stepped.take_next_action().instruction_result(),
                    Some(InstructionResult::MemoryOOG)
                );
                assert_eq!(stepped.memory.len(), 32);
                assert_eq!(&*stepped.memory.context_memory(), &sentinel_bytes);
            }
        }
    }

    #[test]
    fn threaded_and_plain_mstore_first_quadratic_memory_gas_word() {
        let value = U256::from_be_bytes::<32>(core::array::from_fn(|i| {
            (i as u8).wrapping_mul(13).wrapping_add(7)
        }));
        let value_bytes = value.to_be_bytes::<32>();
        let offset = U256::from(704u64);
        const CODE: &[u8] = &[MSTORE, STOP];
        let table = instruction_table::<EthInterpreter, DummyHost>();

        // 23rd word (704..736): expansion cost 3*23 + 23^2/512 = 70 plus 3 static = 73 gas.
        let run_case = |gas: u64, mem: SharedMemory, use_threaded: bool| {
            let mut interp = Interpreter::<EthInterpreter>::new(
                mem,
                ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(CODE))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                gas,
            );
            assert!(interp.stack.push(value));
            assert!(interp.stack.push(offset));
            let mut host = DummyHost::new(SpecId::OSAKA);
            let act = if use_threaded {
                run_threaded(&mut interp, &table, &mut host);
                interp.take_next_action()
            } else {
                interp.run_plain(&table, &mut host)
            };
            (act, interp)
        };

        for (use_threaded, make_mem) in [
            (true, SharedMemory::new as fn() -> SharedMemory),
            (
                true,
                (|| SharedMemory::with_capacity(0)) as fn() -> SharedMemory,
            ),
            (false, SharedMemory::new as fn() -> SharedMemory),
        ] {
            let (oog_act, oog_interp) = run_case(72, make_mem(), use_threaded);
            assert_eq!(
                oog_act.instruction_result(),
                Some(InstructionResult::MemoryOOG)
            );
            assert_eq!(oog_interp.memory.len(), 0);

            let (ok_act, ok_interp) = run_case(73, make_mem(), use_threaded);
            assert_eq!(ok_act.instruction_result(), Some(InstructionResult::Stop));
            assert_eq!(ok_interp.gas.remaining(), 0);
            let mem = ok_interp.memory.context_memory();
            assert_eq!(mem.len(), 736);
            assert!(mem[..704].iter().all(|&b| b == 0));
            assert_eq!(&mem[704..736], &value_bytes);
        }
    }

    #[test]
    fn threaded_calldataload_partial_uses_single_input_borrow() {
        use crate::interpreter::{HostPtr, ReturnDataImpl, RuntimeFlags};
        use core::cell::Cell;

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
            type Stack = crate::Stack;
            type Memory = SharedMemory;
            type Bytecode = ExtBytecode;
            type ReturnData = ReturnDataImpl;
            type Input = AlternatingInputs;
            type RuntimeFlag = RuntimeFlags;
            type Extend = ();
            type Output = InterpreterAction;
        }

        let mut expected = [0_u8; 32];
        expected[0] = 0xcd;
        let expected_word = U256::from_be_bytes(expected);
        let table = instruction_table::<AlternatingWire, DummyHost>();

        for (code, init_stack) in [
            (&[CALLDATALOAD, STOP][..], &[U256::from(1)][..]),
            (&[PUSH1, 1, CALLDATALOAD, STOP][..], &[][..]),
        ] {
            let mut interp = Interpreter::<AlternatingWire> {
                bytecode: ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                gas: Gas::new(100),
                stack: crate::Stack::new(),
                return_data: ReturnDataImpl::default(),
                memory: SharedMemory::new(),
                input: AlternatingInputs {
                    first: CallInput::Bytes(Bytes::from_static(&[0xab, 0xcd])),
                    second: CallInput::Bytes(Bytes::new()),
                    calls: Cell::new(0),
                },
                runtime_flag: RuntimeFlags {
                    is_static: false,
                    spec_id: SpecId::OSAKA,
                },
                extend: (),
                #[cfg(feature = "push-jump-fusion")]
                fuse_push_jumps: 0,
                host: HostPtr::null(),
            };
            for &v in init_stack {
                assert!(interp.stack.push(v));
            }
            run_threaded(&mut interp, &table, &mut DummyHost::new(SpecId::OSAKA));
            assert_eq!(
                interp.take_next_action().instruction_result(),
                Some(InstructionResult::Stop)
            );
            assert_eq!(interp.input.calls.get(), 1);
            assert_eq!(interp.stack.data(), &[expected_word]);
        }
    }

    #[test]
    fn shared_memory_try_expand_and_set_u256_bounds_and_init() {
        let val = U256::from_be_bytes::<32>(core::array::from_fn(|i| (i as u8) * 3 + 1));
        let mut mem = SharedMemory::new();
        assert!(!mem.try_expand_and_set_u256(usize::MAX, 32, &val));
        assert!(!mem.try_expand_and_set_u256(1, 32, &val));
        assert_eq!(mem.len(), 0);

        assert!(mem.try_expand_and_set_u256(0, 32, &val));
        assert_eq!(mem.len(), 32);
        assert_eq!(&*mem.context_memory(), &val.to_be_bytes::<32>());

        assert!(mem.try_expand_and_set_u256(33, 96, &val));
        let bytes = mem.context_memory();
        assert_eq!(bytes.len(), 96);
        assert_eq!(bytes[32], 0);
        assert_eq!(&bytes[33..65], &val.to_be_bytes::<32>());
        assert!(bytes[65..96].iter().all(|&b| b == 0));
    }

    #[test]
    fn threaded_custom_stack_runs_via_trampoline() {
        use crate::interpreter::{HostPtr, ReturnDataImpl, RuntimeFlags};

        struct WrappedStack(crate::Stack);

        impl StackTr for WrappedStack {
            fn len(&self) -> usize {
                self.0.len()
            }
            fn data(&self) -> &[U256] {
                self.0.data()
            }
            fn clear(&mut self) {
                self.0.clear();
            }
            fn push(&mut self, value: U256) -> bool {
                self.0.push(value)
            }
            fn push_slice(&mut self, slice: &[u8]) -> bool {
                <crate::Stack as StackTr>::push_slice(&mut self.0, slice)
            }
            fn popn<const N: usize>(&mut self) -> Option<[U256; N]> {
                <crate::Stack as StackTr>::popn::<N>(&mut self.0)
            }
            fn popn_top<const POPN: usize>(&mut self) -> Option<([U256; POPN], &mut U256)> {
                <crate::Stack as StackTr>::popn_top::<POPN>(&mut self.0)
            }
            fn exchange(&mut self, n: usize, m: usize) -> bool {
                self.0.exchange(n, m)
            }
            fn dup(&mut self, n: usize) -> bool {
                self.0.dup(n)
            }
        }

        struct CustomStackWire;

        impl InterpreterTypes for CustomStackWire {
            type Stack = WrappedStack;
            type Memory = SharedMemory;
            type Bytecode = ExtBytecode;
            type ReturnData = ReturnDataImpl;
            type Input = InputsImpl;
            type RuntimeFlag = RuntimeFlags;
            type Extend = ();
            type Output = InterpreterAction;
        }

        assert!(WrappedStack::stack_witness().is_none());
        let mut interp = Interpreter::<CustomStackWire> {
            bytecode: ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                PUSH1, 7, PUSH1, 35, ADD, STOP,
            ]))),
            gas: Gas::new(100),
            stack: WrappedStack(crate::Stack::new()),
            return_data: ReturnDataImpl::default(),
            memory: SharedMemory::new(),
            input: InputsImpl::default(),
            runtime_flag: RuntimeFlags {
                is_static: false,
                spec_id: SpecId::OSAKA,
            },
            extend: (),
            #[cfg(feature = "push-jump-fusion")]
            fuse_push_jumps: 0,
            host: HostPtr::null(),
        };
        let table = instruction_table::<CustomStackWire, DummyHost>();
        run_threaded(&mut interp, &table, &mut DummyHost::new(SpecId::OSAKA));
        assert_eq!(
            interp.take_next_action().instruction_result(),
            Some(InstructionResult::Stop)
        );
        assert_eq!(interp.stack.data(), &[U256::from(42)]);
        assert_eq!(interp.gas.remaining(), 91);
    }

    #[test]
    fn threaded_mstore_rejects_inconsistent_memory_gas_counter() {
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let val = U256::from(42);
        let sentinel = U256::from_be_bytes::<32>(core::array::from_fn(|i| {
            (i as u8).wrapping_mul(7).wrapping_add(0xa5)
        }));
        let sentinel_bytes = sentinel.to_be_bytes::<32>();

        for (code, init_stack) in [
            (&[MSTORE, STOP][..], &[val, U256::ZERO][..]),
            (&[PUSH1, 0, MSTORE, STOP][..], &[val][..]),
            (&[PUSH1, 42, PUSH1, 0, MSTORE, STOP][..], &[][..]),
        ] {
            let mut interp = Interpreter::<EthInterpreter>::new(
                SharedMemory::with_capacity(0),
                ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                100_000,
            );
            for &v in init_stack {
                assert!(interp.stack.push(v));
            }
            let _ = interp.gas.memory_mut().set_words_num(1, 3);
            let mut host = DummyHost::new(SpecId::OSAKA);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_threaded(&mut interp, &table, &mut host);
            }));
            assert!(res.is_err(), "code={code:x?}");
            assert_eq!(interp.memory.len(), 0, "code={code:x?}");
        }

        let mut interp = Interpreter::<EthInterpreter>::new(
            SharedMemory::with_capacity(32),
            ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[MSTORE, STOP]))),
            InputsImpl::default(),
            false,
            SpecId::OSAKA,
            100_000,
        );
        interp.memory.resize(32);
        interp.memory.set_u256(0, sentinel);
        let _ = interp.gas.memory_mut().set_words_num(2, 6);
        assert!(interp.stack.push(val));
        assert!(interp.stack.push(U256::from(1)));
        let mut host = DummyHost::new(SpecId::OSAKA);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_threaded(&mut interp, &table, &mut host);
        }));
        assert!(res.is_err());
        assert_eq!(interp.memory.len(), 32);
        assert_eq!(&*interp.memory.context_memory(), &sentinel_bytes);

        let mut mem = SharedMemory::with_capacity(32);
        mem.resize(32);
        mem.set_u256(0, sentinel);
        let overflow = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mem.set_u256_ref_checked(usize::MAX, &val);
        }));
        assert!(overflow.is_err());
        assert_eq!(&*mem.context_memory(), &sentinel_bytes);
    }

    #[test]
    fn threaded_mload_rejects_inconsistent_memory_gas_counter() {
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let sentinel = U256::from_be_bytes::<32>(core::array::from_fn(|i| {
            (i as u8).wrapping_mul(11).wrapping_add(0x5a)
        }));
        let sentinel_bytes = sentinel.to_be_bytes::<32>();

        for (code, init_stack) in [
            (&[MLOAD, STOP][..], &[U256::ZERO][..]),
            (&[PUSH1, 0, MLOAD, STOP][..], &[][..]),
        ] {
            let mut interp = Interpreter::<EthInterpreter>::new(
                SharedMemory::with_capacity(0),
                ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                100_000,
            );
            for &v in init_stack {
                assert!(interp.stack.push(v));
            }
            let _ = interp.gas.memory_mut().set_words_num(1, 3);
            let mut host = DummyHost::new(SpecId::OSAKA);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_threaded(&mut interp, &table, &mut host);
            }));
            assert!(res.is_err(), "code={code:x?}");
            assert_eq!(interp.stack.data(), init_stack, "code={code:x?}");
            assert_eq!(interp.memory.len(), 0, "code={code:x?}");
        }

        for (code, init_stack) in [
            (&[MLOAD, STOP][..], &[U256::from(1)][..]),
            (&[PUSH1, 1, MLOAD, STOP][..], &[][..]),
        ] {
            let mut interp = Interpreter::<EthInterpreter>::new(
                SharedMemory::with_capacity(32),
                ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                100_000,
            );
            interp.memory.resize(32);
            interp.memory.set_u256(0, sentinel);
            let _ = interp.gas.memory_mut().set_words_num(2, 6);
            for &v in init_stack {
                assert!(interp.stack.push(v));
            }
            let mut host = DummyHost::new(SpecId::OSAKA);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_threaded(&mut interp, &table, &mut host);
            }));
            assert!(res.is_err(), "code={code:x?}");
            assert_eq!(interp.stack.data(), init_stack, "code={code:x?}");
            assert_eq!(interp.memory.len(), 32, "code={code:x?}");
            assert_eq!(&*interp.memory.context_memory(), &sentinel_bytes);
        }
    }

    #[test]
    fn threaded_custom_memory_short_global_slice_panics_before_calldataload() {
        use crate::interpreter::{HostPtr, ReturnDataImpl, RuntimeFlags};
        use core::cell::{Ref, RefCell};
        use core::ops::Range;

        struct ShortSliceMemory {
            inner: SharedMemory,
            global_bytes: RefCell<Vec<u8>>,
        }

        impl ShortSliceMemory {
            fn new(global_bytes: Vec<u8>) -> Self {
                Self {
                    inner: SharedMemory::new(),
                    global_bytes: RefCell::new(global_bytes),
                }
            }
        }

        impl MemoryTr for ShortSliceMemory {
            fn set_data(
                &mut self,
                memory_offset: usize,
                data_offset: usize,
                len: usize,
                data: &[u8],
            ) {
                <SharedMemory as MemoryTr>::set_data(
                    &mut self.inner,
                    memory_offset,
                    data_offset,
                    len,
                    data,
                );
            }
            fn set_data_from_global(
                &mut self,
                memory_offset: usize,
                data_offset: usize,
                len: usize,
                data_range: Range<usize>,
            ) {
                <SharedMemory as MemoryTr>::set_data_from_global(
                    &mut self.inner,
                    memory_offset,
                    data_offset,
                    len,
                    data_range,
                );
            }
            fn global_slice(&self, _range: Range<usize>) -> Ref<'_, [u8]> {
                Ref::map(self.global_bytes.borrow(), Vec::as_slice)
            }
            fn local_memory_offset(&self) -> usize {
                <SharedMemory as MemoryTr>::local_memory_offset(&self.inner)
            }
            fn set(&mut self, memory_offset: usize, data: &[u8]) {
                <SharedMemory as MemoryTr>::set(&mut self.inner, memory_offset, data);
            }
            fn size(&self) -> usize {
                <SharedMemory as MemoryTr>::size(&self.inner)
            }
            fn copy(&mut self, destination: usize, source: usize, len: usize) {
                <SharedMemory as MemoryTr>::copy(&mut self.inner, destination, source, len);
            }
            fn slice(&self, range: Range<usize>) -> Ref<'_, [u8]> {
                <SharedMemory as MemoryTr>::slice(&self.inner, range)
            }
            fn resize(&mut self, new_size: usize) -> bool {
                <SharedMemory as MemoryTr>::resize(&mut self.inner, new_size)
            }
            #[cfg(feature = "memory_limit")]
            fn limit_reached(&self, offset: usize, len: usize) -> bool {
                <SharedMemory as MemoryTr>::limit_reached(&self.inner, offset, len)
            }
        }

        struct CustomMemoryWire;

        impl InterpreterTypes for CustomMemoryWire {
            type Stack = crate::Stack;
            type Memory = ShortSliceMemory;
            type Bytecode = ExtBytecode;
            type ReturnData = ReturnDataImpl;
            type Input = InputsImpl;
            type RuntimeFlag = RuntimeFlags;
            type Extend = ();
            type Output = InterpreterAction;
        }

        assert!(ShortSliceMemory::memory_witness().is_none());
        let table = instruction_table::<CustomMemoryWire, DummyHost>();
        let build = |code: &[u8], init_stack: &[U256], range: Range<usize>, backing: Vec<u8>| {
            let mut interp = Interpreter::<CustomMemoryWire> {
                bytecode: ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                gas: Gas::new(100),
                stack: crate::Stack::new(),
                return_data: ReturnDataImpl::default(),
                memory: ShortSliceMemory::new(backing),
                input: InputsImpl {
                    input: CallInput::SharedBuffer(range),
                    ..InputsImpl::default()
                },
                runtime_flag: RuntimeFlags {
                    is_static: false,
                    spec_id: SpecId::OSAKA,
                },
                extend: (),
                #[cfg(feature = "push-jump-fusion")]
                fuse_push_jumps: 0,
                host: HostPtr::null(),
            };
            for &v in init_stack {
                assert!(interp.stack.push(v));
            }
            interp
        };

        for (range, backing, offset) in [
            (0..32, Vec::new(), 0u8),
            (0..32, vec![0xaa; 31], 0u8),
            (0..16, Vec::new(), 0u8),
            (0..16, vec![0xbb; 8], 1u8),
        ] {
            for (code, init_stack) in [
                (&[CALLDATALOAD, STOP][..], &[U256::from(offset)][..]),
                (&[PUSH1, offset, CALLDATALOAD, STOP][..], &[][..]),
            ] {
                let mut interp = build(code, init_stack, range.clone(), backing.clone());
                let mut host = DummyHost::new(SpecId::OSAKA);
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_threaded(&mut interp, &table, &mut host);
                }));
                assert!(
                    res.is_err(),
                    "code={code:x?} range={range:?} backing_len={}",
                    backing.len()
                );
                assert_eq!(interp.stack.data(), init_stack);
            }
        }

        for (range, offset) in [(usize::MAX..usize::MAX, 0u8), (0..32, 32u8)] {
            for (code, init_stack) in [
                (&[CALLDATALOAD, STOP][..], &[U256::from(offset)][..]),
                (&[PUSH1, offset, CALLDATALOAD, STOP][..], &[][..]),
            ] {
                let mut interp = build(code, init_stack, range.clone(), Vec::new());
                run_threaded(&mut interp, &table, &mut DummyHost::new(SpecId::OSAKA));
                assert_eq!(
                    interp.take_next_action().instruction_result(),
                    Some(InstructionResult::Stop)
                );
                assert_eq!(interp.stack.data(), &[U256::ZERO]);
            }
        }

        let full_bytes: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_add(1));
        let full_word = U256::from_be_bytes(full_bytes);
        let mut partial_expected = [0u8; 32];
        partial_expected[..3].copy_from_slice(&[0x22, 0x33, 0x44]);
        let partial_word = U256::from_be_bytes(partial_expected);
        for (range, backing, offset, expected) in [
            (0..32, full_bytes.to_vec(), 0u8, full_word),
            (0..4, vec![0x11, 0x22, 0x33, 0x44], 1u8, partial_word),
        ] {
            for (code, init_stack) in [
                (&[CALLDATALOAD, STOP][..], &[U256::from(offset)][..]),
                (&[PUSH1, offset, CALLDATALOAD, STOP][..], &[][..]),
            ] {
                let mut interp = build(code, init_stack, range.clone(), backing.clone());
                run_threaded(&mut interp, &table, &mut DummyHost::new(SpecId::OSAKA));
                assert_eq!(
                    interp.take_next_action().instruction_result(),
                    Some(InstructionResult::Stop)
                );
                assert_eq!(interp.stack.data(), &[expected]);
            }
        }
    }

    #[cfg(feature = "memory_limit")]
    #[test]
    fn threaded_memory_limit_oog() {
        let table = instruction_table::<EthInterpreter, DummyHost>();
        let make_limited = || SharedMemory::new_with_memory_limit(64);
        let cases: &[(&[u8], &[U256])] = &[
            (&[MSTORE, STOP], &[U256::from(1), U256::from(64)]),
            (&[MSTORE, STOP], &[U256::from(1), U256::from(33)]),
            (&[PUSH1, 64, MSTORE, STOP], &[U256::from(1)]),
            (&[PUSH1, 1, PUSH1, 64, MSTORE, STOP], &[]),
            (&[MLOAD, STOP], &[U256::from(64)]),
            (&[MSTORE8, STOP], &[U256::from(1), U256::from(64)]),
            (&[KECCAK256, STOP], &[U256::from(96), U256::ZERO]),
        ];
        for &(code, stack) in cases {
            let (act, _) = assert_threaded_matches_step_full(
                code,
                stack,
                100_000,
                SpecId::OSAKA,
                InputsImpl::default(),
                make_limited,
                &table,
            );
            assert_eq!(
                act.instruction_result(),
                Some(InstructionResult::MemoryLimitOOG),
                "code={code:x?}"
            );
        }
    }
}
