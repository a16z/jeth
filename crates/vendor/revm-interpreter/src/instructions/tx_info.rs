use crate::{
    interpreter_types::{InterpreterTypes, RuntimeFlag, StackTr},
    Host,
};

use crate::{InstructionContext, Ip};

/// Implements the GASPRICE instruction.
///
/// Gets the gas price of the originating transaction.
pub fn gasprice<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, GASPRICE);
    push!(interpreter, host.effective_gas_price());
    ip
}

/// Implements the ORIGIN instruction.
///
/// Gets the execution origination address.
pub fn origin<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, ORIGIN);
    push!(interpreter, host.caller().into_word().into());
    ip
}

/// Implements the BLOBHASH instruction.
///
/// EIP-4844: Shard Blob Transactions - gets the hash of a transaction blob.
pub fn blob_hash<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, BLOBHASH);
    check!(interpreter, CANCUN);
    popn_top!([], index, interpreter);
    let i = as_usize_saturated!(*index);
    *index = host.blob_hash(i).unwrap_or_default();
    ip
}
