mod call_helpers;

pub use call_helpers::{
    get_memory_input_and_out_ranges, load_acc_and_calc_gas, load_account_delegated,
    load_account_delegated_handle_error, resize_memory,
};

use crate::{
    instructions::utility::IntoAddress,
    interpreter_action::FrameInput,
    interpreter_types::{InputsTr, InterpreterTypes, MemoryTr, RuntimeFlag, StackTr},
    CallInput, CallInputs, CallScheme, CallValue, CreateInputs, Host, InstructionResult,
    InterpreterAction,
};
use context_interface::CreateScheme;
use primitives::{hardfork::SpecId, Address, Bytes, B256, U256};
use std::boxed::Box;

use crate::{InstructionContext, Ip};

/// Implements the CREATE/CREATE2 instruction.
///
/// Creates a new contract with provided bytecode.
pub fn create<WIRE: InterpreterTypes, const IS_CREATE2: bool, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    // Static call check is before gas charging (unlike execution-specs where it's
    // inside generic_create). This is safe because CREATE in a static context is
    // always an error regardless of gas accounting.
    require_non_staticcall!(interpreter);

    // EIP-1014: Skinny CREATE2
    if IS_CREATE2 {
        check!(interpreter, PETERSBURG);
    }

    popn!([value, code_offset, len], interpreter);
    let len = as_usize_or_fail!(interpreter, len);

    let mut code = Bytes::new();
    if len != 0 {
        // EIP-3860: Limit and meter initcode
        if interpreter
            .runtime_flag
            .spec_id()
            .is_enabled_in(SpecId::SHANGHAI)
        {
            // Limit is set as double of max contract bytecode size
            if len > host.max_initcode_size() {
                return interpreter.halt(InstructionResult::CreateInitCodeSizeLimit);
            }
            gas!(interpreter, host.gas_params().initcode_cost(len));
        }

        let code_offset = as_usize_or_fail!(interpreter, code_offset);
        resize_memory!(interpreter, host.gas_params(), code_offset, len);

        code = Bytes::copy_from_slice(interpreter.memory.slice_len(code_offset, len).as_ref());
    }

    // EIP-1014: Skinny CREATE2
    let scheme = if IS_CREATE2 {
        popn!([salt], interpreter);
        // SAFETY: `len` is reasonable in size as gas for it is already deducted.
        gas!(interpreter, host.gas_params().create2_cost(len));
        CreateScheme::Create2 { salt }
    } else {
        gas!(interpreter, host.gas_params().create_cost());
        CreateScheme::Create
    };

    // State gas for account creation + contract metadata (EIP-8037)
    if host.is_amsterdam_eip8037_enabled() {
        state_gas!(interpreter, host.gas_params().create_state_gas());
    }

    let mut gas_limit = interpreter.gas.remaining();

    // EIP-150: Gas cost changes for IO-heavy operations
    if interpreter
        .runtime_flag
        .spec_id()
        .is_enabled_in(SpecId::TANGERINE)
    {
        // Take remaining gas and deduce l64 part of it.
        gas_limit = host.gas_params().call_stipend_reduction(gas_limit);
    }
    gas!(interpreter, gas_limit);

    // Call host to interact with target contract
    let create_inputs = CreateInputs::new(
        interpreter.input.target_address(),
        scheme,
        value,
        code,
        gas_limit,
        interpreter.gas.reservoir(),
    );
    interpreter.set_action_at(
        ip,
        InterpreterAction::NewFrame(FrameInput::Create(Box::new(create_inputs))),
    )
}

/// Implements the CALL instruction.
///
/// Message call with value transfer to another account.
pub fn call<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.interpreter();
    static_gas!(interpreter, CALL);
    popn!([local_gas_limit, to, value], interpreter);
    let to = to.into_address();
    // Max gas limit is not possible in real ethereum situation.
    let local_gas_limit = u64::try_from(local_gas_limit).unwrap_or(u64::MAX);
    let has_transfer = !value.is_zero();

    if interpreter.runtime_flag.is_static() && has_transfer {
        return interpreter.halt(InstructionResult::CallNotAllowedInsideStatic);
    }

    let (mut interpreter, host) = context.split_mut();
    let Some((input, return_memory_offset)) =
        get_memory_input_and_out_ranges(&mut interpreter, host.gas_params())
    else {
        return core::ptr::null();
    };

    let Some((gas_limit, bytecode, bytecode_hash)) =
        load_acc_and_calc_gas(&mut context, to, has_transfer, true, local_gas_limit)
    else {
        return core::ptr::null();
    };

    // Call host to interact with target contract
    let mut interpreter = context.into_interpreter();
    interpreter.set_action_at(
        ip,
        InterpreterAction::NewFrame(FrameInput::Call(Box::new(CallInputs {
            input: CallInput::SharedBuffer(input),
            gas_limit,
            target_address: to,
            caller: interpreter.input.target_address(),
            bytecode_address: to,
            known_bytecode: (bytecode_hash, bytecode),
            value: CallValue::Transfer(value),
            scheme: CallScheme::Call,
            is_static: interpreter.runtime_flag.is_static(),
            return_memory_offset,
            reservoir: interpreter.gas.reservoir(),
        }))),
    )
}

/// Implements the CALLCODE instruction.
///
/// Message call with alternative account's code.
pub fn call_code<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.interpreter();
    static_gas!(interpreter, CALLCODE);
    popn!([local_gas_limit, to, value], interpreter);
    let to = Address::from_word(B256::from(to));
    // Max gas limit is not possible in real ethereum situation.
    let local_gas_limit = u64::try_from(local_gas_limit).unwrap_or(u64::MAX);
    let has_transfer = !value.is_zero();

    let (mut interpreter, host) = context.split_mut();
    let Some((input, return_memory_offset)) =
        get_memory_input_and_out_ranges(&mut interpreter, host.gas_params())
    else {
        return core::ptr::null();
    };

    let Some((gas_limit, bytecode, bytecode_hash)) =
        load_acc_and_calc_gas(&mut context, to, has_transfer, false, local_gas_limit)
    else {
        return core::ptr::null();
    };

    // Call host to interact with target contract
    let mut interpreter = context.into_interpreter();
    interpreter.set_action_at(
        ip,
        InterpreterAction::NewFrame(FrameInput::Call(Box::new(CallInputs {
            input: CallInput::SharedBuffer(input),
            gas_limit,
            target_address: interpreter.input.target_address(),
            caller: interpreter.input.target_address(),
            bytecode_address: to,
            known_bytecode: (bytecode_hash, bytecode),
            value: CallValue::Transfer(value),
            scheme: CallScheme::CallCode,
            is_static: interpreter.runtime_flag.is_static(),
            return_memory_offset,
            reservoir: interpreter.gas.reservoir(),
        }))),
    )
}

/// Implements the DELEGATECALL instruction.
///
/// Message call with alternative account's code but same sender and value.
pub fn delegate_call<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.interpreter();
    static_gas!(interpreter, DELEGATECALL);
    check!(interpreter, HOMESTEAD);
    popn!([local_gas_limit, to], interpreter);
    let to = Address::from_word(B256::from(to));
    // Max gas limit is not possible in real ethereum situation.
    let local_gas_limit = u64::try_from(local_gas_limit).unwrap_or(u64::MAX);

    let (mut interpreter, host) = context.split_mut();
    let Some((input, return_memory_offset)) =
        get_memory_input_and_out_ranges(&mut interpreter, host.gas_params())
    else {
        return core::ptr::null();
    };

    let Some((gas_limit, bytecode, bytecode_hash)) =
        load_acc_and_calc_gas(&mut context, to, false, false, local_gas_limit)
    else {
        return core::ptr::null();
    };

    // Call host to interact with target contract
    let mut interpreter = context.into_interpreter();
    interpreter.set_action_at(
        ip,
        InterpreterAction::NewFrame(FrameInput::Call(Box::new(CallInputs {
            input: CallInput::SharedBuffer(input),
            gas_limit,
            target_address: interpreter.input.target_address(),
            caller: interpreter.input.caller_address(),
            bytecode_address: to,
            known_bytecode: (bytecode_hash, bytecode),
            value: CallValue::Apparent(interpreter.input.call_value()),
            scheme: CallScheme::DelegateCall,
            is_static: interpreter.runtime_flag.is_static(),
            return_memory_offset,
            reservoir: interpreter.gas.reservoir(),
        }))),
    )
}

/// Implements the STATICCALL instruction.
///
/// Static message call (cannot modify state).
pub fn static_call<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.interpreter();
    static_gas!(interpreter, STATICCALL);
    check!(interpreter, BYZANTIUM);
    popn!([local_gas_limit, to], interpreter);
    let to = Address::from_word(B256::from(to));
    // Max gas limit is not possible in real ethereum situation.
    let local_gas_limit = u64::try_from(local_gas_limit).unwrap_or(u64::MAX);

    let (mut interpreter, host) = context.split_mut();
    let Some((input, return_memory_offset)) =
        get_memory_input_and_out_ranges(&mut interpreter, host.gas_params())
    else {
        return core::ptr::null();
    };

    let Some((gas_limit, bytecode, bytecode_hash)) =
        load_acc_and_calc_gas(&mut context, to, false, false, local_gas_limit)
    else {
        return core::ptr::null();
    };

    // Call host to interact with target contract
    let mut interpreter = context.into_interpreter();
    interpreter.set_action_at(
        ip,
        InterpreterAction::NewFrame(FrameInput::Call(Box::new(CallInputs {
            input: CallInput::SharedBuffer(input),
            gas_limit,
            target_address: to,
            caller: interpreter.input.target_address(),
            bytecode_address: to,
            known_bytecode: (bytecode_hash, bytecode),
            value: CallValue::Transfer(U256::ZERO),
            scheme: CallScheme::StaticCall,
            is_static: true,
            return_memory_offset,
            reservoir: interpreter.gas.reservoir(),
        }))),
    )
}
