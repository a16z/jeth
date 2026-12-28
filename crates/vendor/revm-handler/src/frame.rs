use crate::{
    evm::FrameTr, item_or_result::FrameInitOrResult, precompile_provider::PrecompileProvider,
    CallFrame, CreateFrame, FrameData, FrameResult, ItemOrResult,
};
use context::{result::FromStringError, FrameStack};
use context_interface::{
    context::{take_error, ContextError},
    journaled_state::{account::JournaledAccountTr, JournalCheckpoint, JournalTr},
    local::{FrameToken, OutFrame},
    Cfg, ContextTr, Database,
};
use core::cmp::min;
use derive_where::derive_where;
use interpreter::{
    interpreter::{EthInterpreter, ExtBytecode},
    interpreter_action::FrameInit,
    interpreter_types::ReturnData,
    CallInput, CallInputs, CallOutcome, CallValue, CreateInputs, CreateOutcome, CreateScheme,
    FrameInput, Gas, InputsImpl, InstructionResult, Interpreter, InterpreterAction,
    InterpreterResult, InterpreterTypes, SharedMemory,
};
use primitives::{
    constants::CALL_STACK_LIMIT,
    hardfork::SpecId::{self, HOMESTEAD, LONDON, SPURIOUS_DRAGON},
    keccak256, Address, Bytes, Log, U256,
};
use state::Bytecode;
use std::{boxed::Box, vec::Vec};

/// Frame implementation for Ethereum.
#[derive_where(Clone, Debug; IW,
    <IW as InterpreterTypes>::Stack,
    <IW as InterpreterTypes>::Memory,
    <IW as InterpreterTypes>::Bytecode,
    <IW as InterpreterTypes>::ReturnData,
    <IW as InterpreterTypes>::Input,
    <IW as InterpreterTypes>::RuntimeFlag,
    <IW as InterpreterTypes>::Extend,
)]
pub struct EthFrame<IW: InterpreterTypes = EthInterpreter> {
    /// Frame-specific data (Call, Create, or EOFCreate).
    pub data: FrameData,
    /// Input data for the frame.
    pub input: FrameInput,
    /// Current call depth in the execution stack.
    pub depth: usize,
    /// Journal checkpoint for state reversion.
    pub checkpoint: JournalCheckpoint,
    /// Interpreter instance for executing bytecode.
    pub interpreter: Interpreter<IW>,
    /// Whether the frame has been finished its execution.
    /// Frame is considered finished if it has been called and returned a result.
    pub is_finished: bool,
}

impl<IT: InterpreterTypes> FrameTr for EthFrame<IT> {
    type FrameResult = FrameResult;
    type FrameInit = FrameInit;
}

impl Default for EthFrame<EthInterpreter> {
    fn default() -> Self {
        Self::do_default(Interpreter::default())
    }
}

impl EthFrame<EthInterpreter> {
    /// Creates an new invalid [`EthFrame`].
    pub fn invalid() -> Self {
        Self::do_default(Interpreter::invalid())
    }

    fn do_default(interpreter: Interpreter<EthInterpreter>) -> Self {
        Self {
            data: FrameData::Call(CallFrame {
                return_memory_range: 0..0,
            }),
            input: FrameInput::Empty,
            depth: 0,
            checkpoint: JournalCheckpoint::default(),
            interpreter,
            is_finished: false,
        }
    }

    /// Returns true if the frame has finished execution.
    pub fn is_finished(&self) -> bool {
        self.is_finished
    }

    /// Sets the finished state of the frame.
    pub fn set_finished(&mut self, finished: bool) {
        self.is_finished = finished;
    }
}

/// Type alias for database errors from a context.
pub type ContextTrDbError<CTX> = <<CTX as ContextTr>::Db as Database>::Error;

enum CallPrepOutcome {
    Ready(JournalCheckpoint),
    Immediate {
        result: InterpreterResult,
        was_precompile_called: bool,
        precompile_call_logs: Vec<Log>,
    },
}

enum CompletedFrame {
    Call(core::ops::Range<usize>),
    Create(Address),
}

impl CompletedFrame {
    #[inline(always)]
    fn into_frame_result(self, result: InterpreterResult) -> FrameResult {
        match self {
            CompletedFrame::Call(range) => FrameResult::Call(CallOutcome::new(result, range)),
            CompletedFrame::Create(addr) => {
                FrameResult::Create(CreateOutcome::new(result, Some(addr)))
            }
        }
    }
}

impl EthFrame<EthInterpreter> {
    /// Clear and initialize a frame.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn clear(
        &mut self,
        data: FrameData,
        input: FrameInput,
        depth: usize,
        memory: SharedMemory,
        bytecode: ExtBytecode,
        inputs: InputsImpl,
        is_static: bool,
        spec_id: SpecId,
        gas_limit: u64,
        reservoir_remaining_gas: u64,
        checkpoint: JournalCheckpoint,
    ) {
        let Self {
            data: data_ref,
            input: input_ref,
            depth: depth_ref,
            interpreter,
            checkpoint: checkpoint_ref,
            is_finished: is_finished_ref,
        } = self;
        *data_ref = data;
        *input_ref = input;
        *depth_ref = depth;
        *is_finished_ref = false;
        interpreter.clear(
            memory,
            bytecode,
            inputs,
            is_static,
            spec_id,
            gas_limit,
            reservoir_remaining_gas,
        );
        *checkpoint_ref = checkpoint;
    }

    #[inline(always)]
    fn prepare_call_frame<
        const COLLECT_PRECOMPILE_LOGS: bool,
        CTX: ContextTr,
        PRECOMPILES: PrecompileProvider<CTX, Output = InterpreterResult>,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        ctx: &mut CTX,
        precompiles: &mut PRECOMPILES,
        depth: usize,
        inputs: &CallInputs,
    ) -> Result<CallPrepOutcome, ERROR> {
        let immediate = |instruction_result: InstructionResult| {
            Ok(CallPrepOutcome::Immediate {
                result: InterpreterResult {
                    result: instruction_result,
                    gas: Gas::new_with_regular_gas_and_reservoir(
                        inputs.gas_limit,
                        inputs.reservoir,
                    ),
                    output: Bytes::new(),
                },
                was_precompile_called: false,
                precompile_call_logs: Vec::new(),
            })
        };

        // Check depth
        if depth > CALL_STACK_LIMIT as usize {
            return immediate(InstructionResult::CallTooDeep);
        }

        // Create subroutine checkpoint
        let checkpoint = ctx.journal_mut().checkpoint();

        // Touch address. For "EIP-158 State Clear", this will erase empty accounts.
        if let CallValue::Transfer(value) = inputs.value {
            // Transfer value from caller to called account
            // Target will get touched even if balance transferred is zero.
            if let Some(i) =
                ctx.journal_mut()
                    .transfer_loaded(inputs.caller, inputs.target_address, value)
            {
                ctx.journal_mut().checkpoint_revert(checkpoint);
                return immediate(i.into());
            }
        }

        if let Some(result) = precompiles.run(ctx, inputs).map_err(ERROR::from_string)? {
            let mut logs = Vec::new();
            if result.result.is_ok() {
                // Preserve the reservoir on the result gas so it can be reimbursed.
                // Precompiles don't use reservoir gas, but the first frame carries it.
                ctx.journal_mut().checkpoint_commit();
            } else {
                // clone logs that precompile created, only possible with custom precompiles.
                // checkpoint.log_i will be always correct.
                if COLLECT_PRECOMPILE_LOGS {
                    logs = ctx.journal_mut().logs()[checkpoint.log_i..].to_vec();
                }
                ctx.journal_mut().checkpoint_revert(checkpoint);
            }
            return Ok(CallPrepOutcome::Immediate {
                result,
                was_precompile_called: true,
                precompile_call_logs: logs,
            });
        }

        // Returns success if bytecode is empty.
        if inputs.known_bytecode.1.is_empty() {
            ctx.journal_mut().checkpoint_commit();
            return immediate(InstructionResult::Stop);
        }

        Ok(CallPrepOutcome::Ready(checkpoint))
    }

    /// Make call frame
    #[inline]
    pub fn make_call_frame<
        CTX: ContextTr,
        PRECOMPILES: PrecompileProvider<CTX, Output = InterpreterResult>,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        mut this: OutFrame<'_, Self>,
        ctx: &mut CTX,
        precompiles: &mut PRECOMPILES,
        depth: usize,
        memory: SharedMemory,
        inputs: Box<CallInputs>,
    ) -> Result<ItemOrResult<FrameToken, FrameResult>, ERROR> {
        let checkpoint =
            match Self::prepare_call_frame::<true, _, _, ERROR>(ctx, precompiles, depth, &inputs)? {
                CallPrepOutcome::Ready(checkpoint) => checkpoint,
                CallPrepOutcome::Immediate {
                    result,
                    was_precompile_called,
                    precompile_call_logs,
                } => {
                    return Ok(ItemOrResult::Result(FrameResult::Call(CallOutcome {
                        result,
                        memory_offset: inputs.return_memory_offset.clone(),
                        was_precompile_called,
                        precompile_call_logs,
                    })));
                }
            };

        let (bytecode_hash, bytecode) = inputs.known_bytecode.clone();
        let interpreter_input = InputsImpl {
            target_address: inputs.target_address,
            caller_address: inputs.caller,
            bytecode_address: Some(inputs.bytecode_address),
            input: inputs.input.clone(),
            call_value: inputs.value.get(),
        };
        let is_static = inputs.is_static;
        let gas_limit = inputs.gas_limit;
        let reservoir_remaining_gas = inputs.reservoir;

        // Create interpreter and executes call and push new CallStackFrame.
        this.get(EthFrame::invalid).clear(
            FrameData::Call(CallFrame {
                return_memory_range: inputs.return_memory_offset.clone(),
            }),
            FrameInput::Call(inputs),
            depth,
            memory,
            ExtBytecode::new_with_hash(bytecode, bytecode_hash),
            interpreter_input,
            is_static,
            ctx.cfg().spec().into(),
            gas_limit,
            reservoir_remaining_gas,
            checkpoint,
        );
        Ok(ItemOrResult::Item(this.consume()))
    }

    #[inline]
    fn init_subcall_in_place<
        CTX: ContextTr,
        PRECOMPILES: PrecompileProvider<CTX, Output = InterpreterResult>,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        frame_stack: &mut FrameStack<Self>,
        ctx: &mut CTX,
        precompiles: &mut PRECOMPILES,
        inputs: Box<CallInputs>,
    ) -> Result<(), ERROR> {
        let depth = frame_stack.get().depth + 1;
        let checkpoint = match Self::prepare_call_frame::<false, _, _, ERROR>(
            ctx,
            precompiles,
            depth,
            &inputs,
        )? {
            CallPrepOutcome::Ready(checkpoint) => checkpoint,
            CallPrepOutcome::Immediate { result, .. } => {
                return frame_stack.get().apply_call_return::<_, ERROR>(
                    ctx,
                    result,
                    inputs.return_memory_offset,
                    false,
                );
            }
        };

        let memory = frame_stack.get().interpreter.memory.new_child_context();
        let CallInputs {
            input,
            return_memory_offset,
            gas_limit,
            reservoir,
            bytecode_address,
            known_bytecode: (bytecode_hash, bytecode),
            target_address,
            caller,
            value,
            is_static,
            ..
        } = *inputs;
        let interpreter_input = InputsImpl {
            target_address,
            caller_address: caller,
            bytecode_address: Some(bytecode_address),
            input,
            call_value: value.get(),
        };
        let spec_id = ctx.cfg().spec().into();

        let mut new_frame = frame_stack.get_next();
        new_frame.get(EthFrame::invalid).clear(
            FrameData::Call(CallFrame {
                return_memory_range: return_memory_offset,
            }),
            // Non-inspector execution never reads `EthFrame::input`, avoiding `Bytecode`/`CallInput` clones.
            FrameInput::Empty,
            depth,
            memory,
            ExtBytecode::new_with_hash(bytecode, bytecode_hash),
            interpreter_input,
            is_static,
            spec_id,
            gas_limit,
            reservoir,
            checkpoint,
        );
        let token = new_frame.consume();
        // SAFETY: `token` was produced by `frame_stack.get_next()`.
        unsafe { frame_stack.push(token) };
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn init_subcreate_in_place<
        CTX: ContextTr,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        frame_stack: &mut FrameStack<Self>,
        ctx: &mut CTX,
        inputs: Box<CreateInputs>,
    ) -> Result<(), ERROR> {
        let (depth, memory) = {
            let parent = frame_stack.get();
            (
                parent.depth + 1,
                parent.interpreter.memory.new_child_context(),
            )
        };
        let new_frame = frame_stack.get_next();
        match Self::make_create_frame::<CTX, ERROR>(new_frame, ctx, depth, memory, inputs)? {
            ItemOrResult::Item(token) => {
                // SAFETY: `token` was produced by `frame_stack.get_next()`.
                unsafe { frame_stack.push(token) };
            }
            ItemOrResult::Result(FrameResult::Create(outcome)) => {
                frame_stack.get().apply_create_return::<_, ERROR>(
                    ctx,
                    outcome.result,
                    outcome.address,
                )?;
            }
            ItemOrResult::Result(FrameResult::Call(_)) => unreachable!(),
        }
        Ok(())
    }

    /// Make create frame.
    #[inline]
    pub fn make_create_frame<
        CTX: ContextTr,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        mut this: OutFrame<'_, Self>,
        context: &mut CTX,
        depth: usize,
        memory: SharedMemory,
        inputs: Box<CreateInputs>,
    ) -> Result<ItemOrResult<FrameToken, FrameResult>, ERROR> {
        let reservoir_remaining_gas = inputs.reservoir();
        let spec = context.cfg().spec().into();
        let return_error = |e| {
            Ok(ItemOrResult::Result(FrameResult::Create(CreateOutcome {
                result: InterpreterResult {
                    result: e,
                    gas: Gas::new_with_regular_gas_and_reservoir(
                        inputs.gas_limit(),
                        reservoir_remaining_gas,
                    ),
                    output: Bytes::new(),
                },
                address: None,
            })))
        };

        // Check depth
        if depth > CALL_STACK_LIMIT as usize {
            return return_error(InstructionResult::CallTooDeep);
        }

        // Fetch balance of caller.
        let journal = context.journal_mut();
        let mut caller_info = journal.load_account_mut(inputs.caller())?;

        // Check if caller has enough balance to send to the created contract.
        // decrement of balance is done in the create_account_checkpoint.
        if *caller_info.balance() < inputs.value() {
            return return_error(InstructionResult::OutOfFunds);
        }

        // Increase nonce of caller and check if it overflows
        let old_nonce = caller_info.nonce();
        if !caller_info.bump_nonce() {
            return return_error(InstructionResult::Return);
        };

        // Create address
        let mut init_code_hash = None;
        let created_address = match inputs.scheme() {
            CreateScheme::Create => inputs.caller().create(old_nonce),
            CreateScheme::Create2 { salt } => {
                let init_code_hash = *init_code_hash.insert(keccak256(inputs.init_code()));
                inputs.caller().create2(salt.to_be_bytes(), init_code_hash)
            }
            CreateScheme::Custom { address } => address,
        };

        drop(caller_info); // Drop caller info to avoid borrow checker issues.

        // warm load account.
        journal.load_account(created_address)?;

        // Create account, transfer funds and make the journal checkpoint.
        let checkpoint = match context.journal_mut().create_account_checkpoint(
            inputs.caller(),
            created_address,
            inputs.value(),
            spec,
        ) {
            Ok(checkpoint) => checkpoint,
            Err(e) => return return_error(e.into()),
        };

        let bytecode = ExtBytecode::new_with_optional_hash(
            Bytecode::new_legacy(inputs.init_code().clone()),
            init_code_hash,
        );

        let interpreter_input = InputsImpl {
            target_address: created_address,
            caller_address: inputs.caller(),
            bytecode_address: None,
            input: CallInput::Bytes(Bytes::new()),
            call_value: inputs.value(),
        };
        let gas_limit = inputs.gas_limit();

        this.get(EthFrame::invalid).clear(
            FrameData::Create(CreateFrame { created_address }),
            FrameInput::Create(inputs),
            depth,
            memory,
            bytecode,
            interpreter_input,
            false,
            spec,
            gas_limit,
            reservoir_remaining_gas,
            checkpoint,
        );

        Ok(ItemOrResult::Item(this.consume()))
    }

    /// Initializes a frame with the given context and precompiles.
    pub fn init_with_context<
        CTX: ContextTr,
        PRECOMPILES: PrecompileProvider<CTX, Output = InterpreterResult>,
    >(
        this: OutFrame<'_, Self>,
        ctx: &mut CTX,
        precompiles: &mut PRECOMPILES,
        frame_init: FrameInit,
    ) -> Result<
        ItemOrResult<FrameToken, FrameResult>,
        ContextError<<<CTX as ContextTr>::Db as Database>::Error>,
    > {
        // TODO cleanup inner make functions
        let FrameInit {
            depth,
            memory,
            frame_input,
        } = frame_init;

        match frame_input {
            FrameInput::Call(inputs) => {
                Self::make_call_frame(this, ctx, precompiles, depth, memory, inputs)
            }
            FrameInput::Create(inputs) => Self::make_create_frame(this, ctx, depth, memory, inputs),
            FrameInput::Empty => unreachable!(),
        }
    }
}

impl EthFrame<EthInterpreter> {
    #[inline(always)]
    fn finish_frame<CTX: ContextTr>(
        &mut self,
        context: &mut CTX,
        interpreter_result: &mut InterpreterResult,
    ) -> CompletedFrame {
        let completed = match &self.data {
            FrameData::Call(frame) => {
                if interpreter_result.result.is_ok() {
                    context.journal_mut().checkpoint_commit();
                } else {
                    context.journal_mut().checkpoint_revert(self.checkpoint);
                }
                CompletedFrame::Call(frame.return_memory_range.clone())
            }
            FrameData::Create(frame) => {
                let (cfg, journal) = context.cfg_journal_mut();
                return_create(
                    journal,
                    cfg,
                    self.checkpoint,
                    interpreter_result,
                    frame.created_address,
                );
                CompletedFrame::Create(frame.created_address)
            }
        };
        self.set_finished(true);
        completed
    }

    /// Processes the next interpreter action, either creating a new frame or returning a result.
    pub fn process_next_action<
        CTX: ContextTr,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        &mut self,
        context: &mut CTX,
        next_action: InterpreterAction,
    ) -> Result<FrameInitOrResult<Self>, ERROR> {
        let mut interpreter_result = match next_action {
            InterpreterAction::NewFrame(frame_input) => {
                let depth = self.depth + 1;
                return Ok(ItemOrResult::Item(FrameInit {
                    frame_input,
                    depth,
                    memory: self.interpreter.memory.new_child_context(),
                }));
            }
            InterpreterAction::Return(result) => result,
        };

        let completed = self.finish_frame(context, &mut interpreter_result);
        Ok(ItemOrResult::Result(
            completed.into_frame_result(interpreter_result),
        ))
    }

    #[inline]
    pub(crate) fn step_action_in_place<
        CTX: ContextTr,
        PRECOMPILES: PrecompileProvider<CTX, Output = InterpreterResult>,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        frame_stack: &mut FrameStack<Self>,
        ctx: &mut CTX,
        precompiles: &mut PRECOMPILES,
        action: InterpreterAction,
    ) -> Result<Option<FrameResult>, ERROR> {
        match action {
            InterpreterAction::NewFrame(FrameInput::Call(inputs)) => {
                Self::init_subcall_in_place::<CTX, PRECOMPILES, ERROR>(
                    frame_stack,
                    ctx,
                    precompiles,
                    inputs,
                )?;
                Ok(None)
            }
            InterpreterAction::NewFrame(FrameInput::Create(inputs)) => {
                Self::init_subcreate_in_place::<CTX, ERROR>(frame_stack, ctx, inputs)?;
                Ok(None)
            }
            InterpreterAction::NewFrame(FrameInput::Empty) => unreachable!(),
            InterpreterAction::Return(mut interpreter_result) => {
                let completed = frame_stack
                    .get()
                    .finish_frame(ctx, &mut interpreter_result);
                frame_stack.pop();

                if frame_stack.index().is_none() {
                    return Ok(Some(completed.into_frame_result(interpreter_result)));
                }

                let parent = frame_stack.get();
                match completed {
                    CompletedFrame::Call(range) => {
                        parent.apply_call_return::<_, ERROR>(ctx, interpreter_result, range, true)?;
                    }
                    CompletedFrame::Create(addr) => {
                        parent.apply_create_return::<_, ERROR>(
                            ctx,
                            interpreter_result,
                            Some(addr),
                        )?;
                    }
                }
                Ok(None)
            }
        }
    }

    #[inline]
    pub(crate) fn apply_call_return<
        CTX: ContextTr,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        &mut self,
        ctx: &mut CTX,
        result: InterpreterResult,
        memory_offset: core::ops::Range<usize>,
        free_child_memory: bool,
    ) -> Result<(), ERROR> {
        if free_child_memory {
            self.interpreter.memory.free_child_context();
        }
        take_error::<ERROR, _>(ctx.error())?;

        let out_gas = result.gas;
        let ins_result = result.result;
        let returned_len = result.output.len();
        let mem_length = memory_offset.len();
        let mem_start = memory_offset.start;

        let interpreter = &mut self.interpreter;
        interpreter.return_data.set_buffer(result.output);

        let target_len = min(mem_length, returned_len);

        if ins_result == InstructionResult::FatalExternalError {
            panic!("Fatal external error in insert_call_outcome");
        }

        let item = if ins_result.is_ok() {
            U256::from(1)
        } else {
            U256::ZERO
        };
        let _ = interpreter.stack.push(item);

        if ins_result.is_ok_or_revert() {
            interpreter.gas.erase_cost(out_gas.remaining());
            if target_len > 0 {
                interpreter
                    .memory
                    .set(mem_start, &interpreter.return_data.buffer()[..target_len]);
            }
        }

        handle_reservoir_remaining_gas(&mut interpreter.gas, &out_gas, ins_result);

        if ins_result.is_ok() {
            interpreter.gas.record_refund(out_gas.refunded());
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn apply_create_return<
        CTX: ContextTr,
        ERROR: From<ContextTrDbError<CTX>> + FromStringError,
    >(
        &mut self,
        ctx: &mut CTX,
        result: InterpreterResult,
        address: Option<Address>,
    ) -> Result<(), ERROR> {
        self.interpreter.memory.free_child_context();
        take_error::<ERROR, _>(ctx.error())?;

        let instruction_result = result.result;
        let interpreter = &mut self.interpreter;

        if instruction_result == InstructionResult::Revert {
            interpreter.return_data.set_buffer(result.output);
        } else {
            interpreter.return_data.clear();
        }

        assert_ne!(
            instruction_result,
            InstructionResult::FatalExternalError,
            "Fatal external error in insert_eofcreate_outcome"
        );

        let this_gas = &mut interpreter.gas;
        if instruction_result.is_ok_or_revert() {
            this_gas.erase_cost(result.gas.remaining());
        }

        handle_reservoir_remaining_gas(this_gas, &result.gas, instruction_result);

        let stack_item = if instruction_result.is_ok() {
            this_gas.record_refund(result.gas.refunded());
            address.unwrap_or_default().into_word().into()
        } else {
            U256::ZERO
        };

        let _ = interpreter.stack.push(stack_item);
        Ok(())
    }

    /// Processes a frame result and updates the interpreter state accordingly.
    pub fn return_result<CTX: ContextTr, ERROR: From<ContextTrDbError<CTX>> + FromStringError>(
        &mut self,
        ctx: &mut CTX,
        result: FrameResult,
    ) -> Result<(), ERROR> {
        match result {
            FrameResult::Call(outcome) => {
                self.apply_call_return(ctx, outcome.result, outcome.memory_offset, true)
            }
            FrameResult::Create(outcome) => {
                self.apply_create_return(ctx, outcome.result, outcome.address)
            }
        }
    }
}

/// Handles the remaining gas of the parent frame.
#[inline]
pub fn handle_reservoir_remaining_gas(
    parent_gas: &mut Gas,
    child_gas: &Gas,
    result: InstructionResult,
) {
    if result.is_ok() {
        // On success: parent takes the child's final reservoir.
        parent_gas.set_reservoir(child_gas.reservoir());
        // Accumulate child's state gas into parent's total.
        // Parent may have already charged state gas (e.g., new_account + create) before
        // creating the child frame. Child starts with state_gas_spent=0, so we must add
        // rather than overwrite to preserve the parent's prior charges.
        parent_gas.set_state_gas_spent(parent_gas.state_gas_spent() + child_gas.state_gas_spent());
    } else {
        // On revert or halt: state changes are undone, so ALL state gas returns
        // to the parent's reservoir.
        // - child.state_gas_spent(): state gas the child consumed (state rolled back, so refunded)
        // - child.reservoir(): state gas the child didn't use (including gas returned from
        //   deeper failed frames)
        // This replaces (not adds to) the parent's reservoir because the child started with
        // the parent's reservoir value (REVM doesn't zero it before the call), so the child's
        // total already includes the parent's original reservoir.
        parent_gas.set_reservoir(child_gas.state_gas_spent() + child_gas.reservoir());
    }
}

/// Handles the result of a CREATE operation, including validation and state updates.
pub fn return_create<JOURNAL: JournalTr, CFG: Cfg>(
    journal: &mut JOURNAL,
    cfg: CFG,
    checkpoint: JournalCheckpoint,
    interpreter_result: &mut InterpreterResult,
    address: Address,
) {
    let max_code_size = cfg.max_code_size();
    let is_eip3541_disabled = cfg.is_eip3541_disabled();
    let spec_id = cfg.spec().into();

    // If return is not ok revert and return.
    if !interpreter_result.result.is_ok() {
        journal.checkpoint_revert(checkpoint);
        return;
    }

    // EIP-170: Contract code size limit to 0x6000 (~25kb)
    // EIP-7954 increased this limit to 0x8000 (~32kb).
    // This must be checked BEFORE charging state gas for code deposit,
    // so that oversized code does not incur storage gas costs.
    if spec_id.is_enabled_in(SPURIOUS_DRAGON) && interpreter_result.output.len() > max_code_size {
        journal.checkpoint_revert(checkpoint);
        interpreter_result.result = InstructionResult::CreateContractSizeLimit;
        return;
    }

    // Host error if present on execution
    // If ok, check contract creation limit and calculate gas deduction on output len.
    //
    // EIP-3541: Reject new contract code starting with the 0xEF byte
    if !is_eip3541_disabled
        && spec_id.is_enabled_in(LONDON)
        && interpreter_result.output.first() == Some(&0xEF)
    {
        journal.checkpoint_revert(checkpoint);
        interpreter_result.result = InstructionResult::CreateContractStartingWithEF;
        return;
    }

    // regular gas for code deposit. It is zero in EIP-8037.
    let gas_for_code = cfg
        .gas_params()
        .code_deposit_cost(interpreter_result.output.len());
    if !interpreter_result.gas.record_regular_cost(gas_for_code) {
        // Record code deposit gas cost and check if we are out of gas.
        // EIP-2 point 3: If contract creation does not have enough gas to pay for the
        // final gas fee for adding the contract code to the state, the contract
        // creation fails (i.e. goes out-of-gas) rather than leaving an empty contract.
        if spec_id.is_enabled_in(HOMESTEAD) {
            journal.checkpoint_revert(checkpoint);
            interpreter_result.result = InstructionResult::OutOfGas;
            return;
        } else {
            interpreter_result.output = Bytes::new();
        }
    }

    // EIP-8037: Hash cost for deployed bytecode (keccak256)
    // HASH_COST(L) = 6 × ceil(L / 32)
    // Both CREATE and CREATE2 must pay this cost: it covers hashing the deployed code
    // to compute the code_hash stored in the account. CREATE2's existing keccak256 charge
    // (in create2_cost) is for hashing the init code during address derivation, which is
    // a different hash.
    if cfg.is_amsterdam_eip8037_enabled() {
        let hash_cost = cfg
            .gas_params()
            .keccak256_cost(interpreter_result.output.len());
        if !interpreter_result.gas.record_regular_cost(hash_cost) {
            journal.checkpoint_revert(checkpoint);
            interpreter_result.result = InstructionResult::OutOfGas;
            return;
        }
        // State gas for code deposit (EIP-8037).
        // Charged after size check: only code that passes validation incurs state gas cost.
        //
        // Note: This should be last operation before checkpoint commit as spending state before this messes
        // with refilling of state gas.
        let state_gas_for_code = cfg
            .gas_params()
            .code_deposit_state_gas(interpreter_result.output.len());
        if state_gas_for_code > 0 && !interpreter_result.gas.record_state_cost(state_gas_for_code) {
            journal.checkpoint_revert(checkpoint);
            interpreter_result.result = InstructionResult::OutOfGas;
            return;
        }
    }

    // If we have enough gas we can commit changes.
    journal.checkpoint_commit();

    // Do analysis of bytecode straight away.
    let bytecode = Bytecode::new_legacy(interpreter_result.output.clone());

    // Set code
    journal.set_code(address, bytecode);

    interpreter_result.result = InstructionResult::Return;
}
