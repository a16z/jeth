use crate::{
    instructions::utility::{IntoAddress, IntoU256},
    interpreter_types::{InputsTr, InterpreterTypes, MemoryTr, RuntimeFlag, StackTr},
    Host, InstructionResult,
};
use context_interface::host::LoadError;
use core::cmp::min;
use primitives::{
    hardfork::SpecId::{self, *},
    Bytes, Log, LogData, B256, BLOCK_HASH_HISTORY, U256,
};

use crate::{InstructionContext, Ip};

/// Implements the BALANCE instruction.
///
/// Gets the balance of the given account.
pub fn balance<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, BALANCE);
    popn_top!([], top, interpreter);
    let address = top.into_address();
    let spec_id = interpreter.runtime_flag.spec_id();
    if spec_id.is_enabled_in(BERLIN) {
        let account = berlin_load_account!(interpreter, host, address, false);
        *top = account.balance;
    } else {
        let Ok(account) = host.load_account_info_skip_cold_load(address, false, false) else {
            return interpreter.halt_fatal();
        };
        *top = account.balance;
    };
    ip
}

/// EIP-1884: Repricing for trie-size-dependent opcodes
pub fn selfbalance<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, SELFBALANCE);
    check!(interpreter, ISTANBUL);

    let Some(balance) = host.balance(interpreter.input.target_address()) else {
        return interpreter.halt_fatal();
    };
    push!(interpreter, balance.data);
    ip
}

/// Implements the EXTCODESIZE instruction.
///
/// Gets the size of an account's code.
pub fn extcodesize<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, EXTCODESIZE);
    popn_top!([], top, interpreter);
    let address = top.into_address();

    let spec_id = interpreter.runtime_flag.spec_id();
    if spec_id.is_enabled_in(BERLIN) {
        let account = berlin_load_account!(interpreter, host, address, true);
        // safe to unwrap because we are loading code
        *top = U256::from(account.code.as_ref().unwrap().len());
    } else {
        let Ok(account) = host.load_account_info_skip_cold_load(address, true, false) else {
            return interpreter.halt_fatal();
        };
        // safe to unwrap because we are loading code
        *top = U256::from(account.code.as_ref().unwrap().len());
    }
    ip
}

/// EIP-1052: EXTCODEHASH opcode
pub fn extcodehash<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, EXTCODEHASH);
    check!(interpreter, CONSTANTINOPLE);
    popn_top!([], top, interpreter);
    let address = top.into_address();

    let spec_id = interpreter.runtime_flag.spec_id();
    let account = if spec_id.is_enabled_in(BERLIN) {
        berlin_load_account!(interpreter, host, address, false)
    } else {
        let Ok(account) = host.load_account_info_skip_cold_load(address, false, false) else {
            return interpreter.halt_fatal();
        };
        account
    };
    // if account is empty, code hash is zero
    let code_hash = if account.is_empty() {
        B256::ZERO
    } else {
        account.code_hash
    };
    *top = code_hash.into_u256();
    ip
}

/// Implements the EXTCODECOPY instruction.
///
/// Copies a portion of an account's code to memory.
pub fn extcodecopy<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, EXTCODECOPY);
    popn!([address, memory_offset, code_offset, len_u256], interpreter);
    let address = address.into_address();

    let spec_id = interpreter.runtime_flag.spec_id();

    let len = as_usize_or_fail!(interpreter, len_u256);
    gas!(interpreter, host.gas_params().extcodecopy(len));

    let mut memory_offset_usize = 0;
    // resize memory only if len is not zero
    if len != 0 {
        // fail on casting of memory_offset only if len is not zero.
        memory_offset_usize = as_usize_or_fail!(interpreter, memory_offset);
        // Resize memory to fit the code
        resize_memory!(interpreter, host.gas_params(), memory_offset_usize, len);
    }

    let code = if spec_id.is_enabled_in(BERLIN) {
        let account = berlin_load_account!(interpreter, host, address, true);
        account.code.as_ref().unwrap().original_bytes()
    } else {
        let Some(code) = host.load_account_code(address) else {
            return interpreter.halt_fatal();
        };
        code.data
    };

    let code_offset_usize = min(as_usize_saturated!(code_offset), code.len());

    // Note: This can't panic because we resized memory to fit.
    // len zero is handled in set_data
    interpreter
        .memory
        .set_data(memory_offset_usize, code_offset_usize, len, &code);
    ip
}

/// Implements the BLOCKHASH instruction.
///
/// Gets the hash of one of the 256 most recent complete blocks.
pub fn blockhash<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, BLOCKHASH);
    popn_top!([], number, interpreter);

    let requested_number = *number;
    let block_number = host.block_number();

    let Some(diff) = block_number.checked_sub(requested_number) else {
        *number = U256::ZERO;
        return ip;
    };

    let diff = as_u64_saturated!(diff);

    // blockhash should push zero if number is same as current block number.
    if diff == 0 {
        *number = U256::ZERO;
        return ip;
    }

    *number = if diff <= BLOCK_HASH_HISTORY {
        let Some(hash) = host.block_hash(as_u64_saturated!(requested_number)) else {
            return interpreter.halt_fatal();
        };
        U256::from_be_bytes(hash.0)
    } else {
        U256::ZERO
    };
    ip
}

/// Implements the SLOAD instruction.
///
/// Loads a word from storage.
pub fn sload<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, SLOAD);
    popn_top!([], index, interpreter);
    let spec_id = interpreter.runtime_flag.spec_id();
    let target = interpreter.input.target_address();

    if spec_id.is_enabled_in(BERLIN) {
        let additional_cold_cost = host.gas_params().cold_storage_additional_cost();
        let skip_cold = interpreter.gas.remaining() < additional_cold_cost;
        let res = host.sload_skip_cold_load(target, *index, skip_cold);
        match res {
            Ok(storage) => {
                if storage.is_cold {
                    gas!(interpreter, additional_cold_cost);
                }

                *index = storage.data;
            }
            Err(LoadError::ColdLoadSkipped) => return interpreter.halt_oog(),
            Err(LoadError::DBError) => return interpreter.halt_fatal(),
        }
    } else {
        let Some(storage) = host.sload(target, *index) else {
            return interpreter.halt_fatal();
        };
        *index = storage.data;
    };
    ip
}

/// Implements the SSTORE instruction.
///
/// Stores a word to storage.
pub fn sstore<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    require_non_staticcall!(interpreter);
    popn!([index, value], interpreter);

    let target = interpreter.input.target_address();
    let spec_id = interpreter.runtime_flag.spec_id();

    // EIP-2200: Structured Definitions for Net Gas Metering
    // If gasleft is less than or equal to gas stipend, fail the current call frame with ‘out of gas’ exception.
    if spec_id.is_enabled_in(ISTANBUL)
        && interpreter.gas.remaining() <= host.gas_params().call_stipend()
    {
        return interpreter.halt(InstructionResult::ReentrancySentryOOG);
    }

    gas!(interpreter, host.gas_params().sstore_static_gas());

    let state_load = if spec_id.is_enabled_in(BERLIN) {
        let additional_cold_cost = host.gas_params().cold_storage_additional_cost();
        let skip_cold = interpreter.gas.remaining() < additional_cold_cost;
        let res = host.sstore_skip_cold_load(target, index, value, skip_cold);
        match res {
            Ok(load) => load,
            Err(LoadError::ColdLoadSkipped) => return interpreter.halt_oog(),
            Err(LoadError::DBError) => return interpreter.halt_fatal(),
        }
    } else {
        let Some(load) = host.sstore(target, index, value) else {
            return interpreter.halt_fatal();
        };
        load
    };

    let is_istanbul = spec_id.is_enabled_in(ISTANBUL);

    // dynamic gas
    gas!(
        interpreter,
        host.gas_params()
            .sstore_dynamic_gas(is_istanbul, &state_load.data, state_load.is_cold)
    );

    // state gas for new slot creation (EIP-8037)
    if host.is_amsterdam_eip8037_enabled() {
        state_gas!(
            interpreter,
            host.gas_params().sstore_state_gas(&state_load.data)
        );
    }

    // refund
    interpreter.gas.record_refund(
        host.gas_params()
            .sstore_refund(is_istanbul, &state_load.data),
    );
    ip
}

/// EIP-1153: Transient storage opcodes
/// Store value to transient storage
pub fn tstore<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, TSTORE);
    check!(interpreter, CANCUN);
    require_non_staticcall!(interpreter);
    popn!([index, value], interpreter);

    host.tstore(interpreter.input.target_address(), index, value);
    ip
}

/// EIP-1153: Transient storage opcodes
/// Load value from transient storage
pub fn tload<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, TLOAD);
    check!(interpreter, CANCUN);
    popn_top!([], index, interpreter);

    *index = host.tload(interpreter.input.target_address(), *index);
    ip
}

/// Implements the LOG0-LOG4 instructions.
///
/// Appends log record with N topics.
pub fn log<const N: usize, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, impl InterpreterTypes>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    // LOG0..=LOG4 share one static gas.
    static_gas!(interpreter, LOG0);
    require_non_staticcall!(interpreter);

    popn!([offset, len], interpreter);
    let len = as_usize_or_fail!(interpreter, len);
    gas!(interpreter, host.gas_params().log_cost(N as u8, len as u64));
    let data = if len == 0 {
        Bytes::new()
    } else {
        let offset = as_usize_or_fail!(interpreter, offset);
        // Resize memory to fit the data
        resize_memory!(interpreter, host.gas_params(), offset, len);
        Bytes::copy_from_slice(interpreter.memory.slice_len(offset, len).as_ref())
    };
    let Some(topics) = interpreter.stack.popn::<N>() else {
        return interpreter.halt_underflow();
    };

    let log = Log {
        address: interpreter.input.target_address(),
        data: LogData::new(topics.into_iter().map(B256::from).collect(), data)
            .expect("LogData should have <=4 topics"),
    };

    host.log(log);
    ip
}

/// Implements the SELFDESTRUCT instruction.
///
/// Halt execution and register account for later deletion.
pub fn selfdestruct<WIRE: InterpreterTypes, H: Host + ?Sized>(
    _ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, SELFDESTRUCT);
    require_non_staticcall!(interpreter);
    popn!([target], interpreter);
    let target = target.into_address();
    let spec = interpreter.runtime_flag.spec_id();

    let cold_load_gas = host.gas_params().selfdestruct_cold_cost();

    let skip_cold_load = interpreter.gas.remaining() < cold_load_gas;
    let res = match host.selfdestruct(interpreter.input.target_address(), target, skip_cold_load) {
        Ok(res) => res,
        Err(LoadError::ColdLoadSkipped) => return interpreter.halt_oog(),
        Err(LoadError::DBError) => return interpreter.halt_fatal(),
    };

    // EIP-161: State trie clearing (invariant-preserving alternative)
    let should_charge_topup = if spec.is_enabled_in(SpecId::SPURIOUS_DRAGON) {
        res.had_value && !res.target_exists
    } else {
        !res.target_exists
    };

    gas!(
        interpreter,
        host.gas_params()
            .selfdestruct_cost(should_charge_topup, res.is_cold)
    );

    // State gas for new account creation (EIP-8037)
    if host.is_amsterdam_eip8037_enabled() && should_charge_topup {
        state_gas!(interpreter, host.gas_params().new_account_state_gas());
    }

    if !res.previously_destroyed {
        interpreter
            .gas
            .record_refund(host.gas_params().selfdestruct_refund());
    }

    interpreter.halt(InstructionResult::SelfDestruct)
}
