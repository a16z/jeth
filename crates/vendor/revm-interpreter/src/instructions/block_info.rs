use crate::{
    interpreter_types::{InterpreterTypes, RuntimeFlag, StackTr},
    Host,
};
use primitives::hardfork::SpecId::*;

use crate::{InstructionContext, Ip};

/// EIP-1344: ChainID opcode
pub fn chainid<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, CHAINID);
    check!(interpreter, ISTANBUL);
    push!(interpreter, host.chain_id());
    ip
}

/// Implements the COINBASE instruction.
///
/// Pushes the current block's beneficiary address onto the stack.
pub fn coinbase<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, COINBASE);
    push!(interpreter, host.beneficiary().into_word().into());
    ip
}

/// Implements the TIMESTAMP instruction.
///
/// Pushes the current block's timestamp onto the stack.
pub fn timestamp<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, TIMESTAMP);
    push!(interpreter, host.timestamp());
    ip
}

/// Implements the NUMBER instruction.
///
/// Pushes the current block number onto the stack.
pub fn block_number<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, NUMBER);
    push!(interpreter, host.block_number());
    ip
}

/// Implements the DIFFICULTY/PREVRANDAO instruction.
///
/// Pushes the block difficulty (pre-merge) or prevrandao (post-merge) onto the stack.
pub fn difficulty<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, DIFFICULTY);
    if interpreter.runtime_flag.spec_id().is_enabled_in(MERGE) {
        // Unwrap is safe as this fields is checked in validation handler.
        push!(interpreter, host.prevrandao().unwrap());
    } else {
        push!(interpreter, host.difficulty());
    }
    ip
}

/// Implements the GASLIMIT instruction.
///
/// Pushes the current block's gas limit onto the stack.
pub fn gaslimit<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, GASLIMIT);
    push!(interpreter, host.gas_limit());
    ip
}

/// EIP-3198: BASEFEE opcode
pub fn basefee<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, BASEFEE);
    check!(interpreter, LONDON);
    push!(interpreter, host.basefee());
    ip
}

/// EIP-7516: BLOBBASEFEE opcode
pub fn blob_basefee<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, BLOBBASEFEE);
    check!(interpreter, CANCUN);
    push!(interpreter, host.blob_gasprice());
    ip
}

/// EIP-7843: SLOTNUM opcode
pub fn slot_num<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, SLOTNUM);
    check!(interpreter, AMSTERDAM);
    push!(interpreter, host.slot_num());
    ip
}
