use crate::{
    frame::return_create, instructions::InstructionProvider, item_or_result::FrameInitOrResult,
    CallFrame, EthFrame, FrameData, FrameResult, ItemOrResult, PrecompileProvider,
};
use auto_impl::auto_impl;
use context::{result::FromStringError, Cfg, ContextTr, Database, Evm, FrameStack};
use context_interface::{context::ContextError, journaled_state::JournalTr};
use interpreter::{
    interpreter::{EthInterpreter, ExtBytecode},
    interpreter_action::FrameInit,
    CallInputs, CallOutcome, CallValue, CreateInputs, CreateOutcome, FrameInput, Gas, InputsImpl,
    InstructionResult, InterpreterAction, InterpreterResult,
};
use primitives::{constants::CALL_STACK_LIMIT, Address, Bytes};
use std::boxed::Box;

/// Type alias for database error within a context
pub type ContextDbError<CTX> = ContextError<ContextTrDbError<CTX>>;

/// Type alias for frame error within a context
pub type ContextTrDbError<CTX> = <<CTX as ContextTr>::Db as Database>::Error;

/// Type alias for frame init result
pub type FrameInitResult<'a, F> = ItemOrResult<&'a mut F, <F as FrameTr>::FrameResult>;

/// Trait for defining a frame type used in EVM execution.
#[auto_impl(&mut, Box)]
pub trait FrameTr {
    /// The result type returned when a frame completes execution.
    type FrameResult: From<FrameResult>;
    /// The initialization type used to create a new frame.
    type FrameInit: From<FrameInit>;
}

/// A trait that integrates context, instruction set, and precompiles to create an EVM struct.
///
/// In addition to execution capabilities, this trait provides getter methods for its component fields.
#[auto_impl(&mut, Box)]
pub trait EvmTr {
    /// The context type that implements ContextTr to provide access to execution state
    type Context: ContextTr;
    /// The instruction set type that implements InstructionProvider to define available operations
    type Instructions: InstructionProvider;
    /// The type containing the available precompiled contracts
    type Precompiles: PrecompileProvider<Self::Context>;
    /// The type containing the frame
    type Frame: FrameTr;

    /// Returns a tuple of references to the context, the frame and the instructions.
    #[allow(clippy::type_complexity)]
    fn all(
        &self,
    ) -> (
        &Self::Context,
        &Self::Instructions,
        &Self::Precompiles,
        &FrameStack<Self::Frame>,
    );

    /// Returns a tuple of mutable references to the context, the frame and the instructions.
    #[allow(clippy::type_complexity)]
    fn all_mut(
        &mut self,
    ) -> (
        &mut Self::Context,
        &mut Self::Instructions,
        &mut Self::Precompiles,
        &mut FrameStack<Self::Frame>,
    );

    /// Returns a mutable reference to the execution context
    #[inline]
    fn ctx(&mut self) -> &mut Self::Context {
        let (ctx, _, _, _) = self.all_mut();
        ctx
    }

    /// Returns a mutable reference to the execution context
    #[inline]
    fn ctx_mut(&mut self) -> &mut Self::Context {
        self.ctx()
    }

    /// Returns an immutable reference to the execution context
    #[inline]
    fn ctx_ref(&self) -> &Self::Context {
        let (ctx, _, _, _) = self.all();
        ctx
    }

    /// Returns mutable references to both the context and instruction set.
    /// This enables atomic access to both components when needed.
    #[inline]
    fn ctx_instructions(&mut self) -> (&mut Self::Context, &mut Self::Instructions) {
        let (ctx, instructions, _, _) = self.all_mut();
        (ctx, instructions)
    }

    /// Returns mutable references to both the context and precompiles.
    /// This enables atomic access to both components when needed.
    #[inline]
    fn ctx_precompiles(&mut self) -> (&mut Self::Context, &mut Self::Precompiles) {
        let (ctx, _, precompiles, _) = self.all_mut();
        (ctx, precompiles)
    }

    /// Returns a mutable reference to the frame stack.
    #[inline]
    fn frame_stack(&mut self) -> &mut FrameStack<Self::Frame> {
        let (_, _, _, frame_stack) = self.all_mut();
        frame_stack
    }

    /// Initializes the frame for the given frame input. Frame is pushed to the frame stack.
    fn frame_init(
        &mut self,
        frame_input: <Self::Frame as FrameTr>::FrameInit,
    ) -> Result<FrameInitResult<'_, Self::Frame>, ContextDbError<Self::Context>>;

    /// Run the frame from the top of the stack. Returns the frame init or result.
    ///
    /// If frame has returned result it would mark it as finished.
    fn frame_run(
        &mut self,
    ) -> Result<FrameInitOrResult<Self::Frame>, ContextDbError<Self::Context>>;

    /// Returns the result of the frame to the caller. Frame is popped from the frame stack.
    /// Consumes the frame result or returns it if there is more frames to run.
    fn frame_return_result(
        &mut self,
        result: <Self::Frame as FrameTr>::FrameResult,
    ) -> Result<Option<<Self::Frame as FrameTr>::FrameResult>, ContextDbError<Self::Context>>;

    /// Executes the full frame loop starting from `first_frame_input`.
    #[doc(hidden)]
    #[inline]
    fn run_exec_loop_inner(
        &mut self,
        first_frame_input: <Self::Frame as FrameTr>::FrameInit,
    ) -> Result<<Self::Frame as FrameTr>::FrameResult, ContextDbError<Self::Context>> {
        if let ItemOrResult::Result(frame_result) = self.frame_init(first_frame_input)? {
            return Ok(frame_result);
        }

        loop {
            let call_or_result = self.frame_run()?;

            let result = match call_or_result {
                ItemOrResult::Item(init) => match self.frame_init(init)? {
                    ItemOrResult::Item(_) => continue,
                    ItemOrResult::Result(result) => result,
                },
                ItemOrResult::Result(result) => result,
            };

            if let Some(result) = self.frame_return_result(result)? {
                return Ok(result);
            }
        }
    }
}

impl<CTX, INSP, I, P> EvmTr for Evm<CTX, INSP, I, P, EthFrame<EthInterpreter>>
where
    CTX: ContextTr,
    I: InstructionProvider<Context = CTX, InterpreterTypes = EthInterpreter>,
    P: PrecompileProvider<CTX, Output = InterpreterResult>,
{
    type Context = CTX;
    type Instructions = I;
    type Precompiles = P;
    type Frame = EthFrame<EthInterpreter>;

    #[inline]
    fn all(
        &self,
    ) -> (
        &Self::Context,
        &Self::Instructions,
        &Self::Precompiles,
        &FrameStack<Self::Frame>,
    ) {
        let ctx = &self.ctx;
        let instructions = &self.instruction;
        let precompiles = &self.precompiles;
        let frame_stack = &self.frame_stack;
        (ctx, instructions, precompiles, frame_stack)
    }

    #[inline]
    fn all_mut(
        &mut self,
    ) -> (
        &mut Self::Context,
        &mut Self::Instructions,
        &mut Self::Precompiles,
        &mut FrameStack<Self::Frame>,
    ) {
        let ctx = &mut self.ctx;
        let instructions = &mut self.instruction;
        let precompiles = &mut self.precompiles;
        let frame_stack = &mut self.frame_stack;
        (ctx, instructions, precompiles, frame_stack)
    }

    /// Initializes the frame for the given frame input. Frame is pushed to the frame stack.
    #[inline]
    fn frame_init(
        &mut self,
        frame_input: <Self::Frame as FrameTr>::FrameInit,
    ) -> Result<FrameInitResult<'_, Self::Frame>, ContextDbError<CTX>> {
        let is_first_init = self.frame_stack.index().is_none();
        let new_frame = if is_first_init {
            self.frame_stack.start_init()
        } else {
            self.frame_stack.get_next()
        };

        let ctx = &mut self.ctx;
        let precompiles = &mut self.precompiles;
        let res = Self::Frame::init_with_context(new_frame, ctx, precompiles, frame_input)?;

        Ok(res.map_item(|token| {
            if is_first_init {
                unsafe { self.frame_stack.end_init(token) };
            } else {
                unsafe { self.frame_stack.push(token) };
            }
            self.frame_stack.get()
        }))
    }

    /// Run the frame from the top of the stack. Returns the frame init or result.
    #[inline]
    fn frame_run(&mut self) -> Result<FrameInitOrResult<Self::Frame>, ContextDbError<CTX>> {
        let frame = self.frame_stack.get();
        let context = &mut self.ctx;
        let instructions = &mut self.instruction;

        let action = frame
            .interpreter
            .run_plain(instructions.instruction_table(), context);

        frame.process_next_action(context, action).inspect(|i| {
            if i.is_result() {
                frame.set_finished(true);
            }
        })
    }

    /// Returns the result of the frame to the caller. Frame is popped from the frame stack.
    #[inline]
    fn frame_return_result(
        &mut self,
        result: <Self::Frame as FrameTr>::FrameResult,
    ) -> Result<Option<<Self::Frame as FrameTr>::FrameResult>, ContextDbError<Self::Context>> {
        if self.frame_stack.get().is_finished() {
            self.frame_stack.pop();
        }
        if self.frame_stack.index().is_none() {
            return Ok(Some(result));
        }
        self.frame_stack
            .get()
            .return_result::<_, ContextDbError<Self::Context>>(&mut self.ctx, result)?;
        Ok(None)
    }

    #[inline]
    fn run_exec_loop_inner(
        &mut self,
        first_frame_input: <Self::Frame as FrameTr>::FrameInit,
    ) -> Result<<Self::Frame as FrameTr>::FrameResult, ContextDbError<Self::Context>> {
        if let ItemOrResult::Result(frame_result) = self.frame_init(first_frame_input)? {
            return Ok(frame_result);
        }

        enum CompletedFrame {
            Call(core::ops::Range<usize>),
            Create(Address),
        }

        loop {
            let action = {
                let frame = self.frame_stack.get();
                frame
                    .interpreter
                    .run_plain(self.instruction.instruction_table(), &mut self.ctx)
            };

            match action {
                InterpreterAction::NewFrame(FrameInput::Call(inputs)) => {
                    exec_subcall_in_place(self, inputs)?;
                }
                InterpreterAction::NewFrame(FrameInput::Create(inputs)) => {
                    exec_subcreate_in_place(self, inputs)?;
                }
                InterpreterAction::NewFrame(FrameInput::Empty) => unreachable!(),
                InterpreterAction::Return(mut interpreter_result) => {
                    let finished = self.frame_stack.get();
                    let completed = match &finished.data {
                        FrameData::Call(call_frame) => {
                            if interpreter_result.result.is_ok() {
                                self.ctx.journal_mut().checkpoint_commit();
                            } else {
                                self.ctx.journal_mut().checkpoint_revert(finished.checkpoint);
                            }
                            CompletedFrame::Call(call_frame.return_memory_range.clone())
                        }
                        FrameData::Create(create_frame) => {
                            let (cfg, journal) = self.ctx.cfg_journal_mut();
                            return_create(
                                journal,
                                cfg,
                                finished.checkpoint,
                                &mut interpreter_result,
                                create_frame.created_address,
                            );
                            CompletedFrame::Create(create_frame.created_address)
                        }
                    };
                    finished.set_finished(true);
                    self.frame_stack.pop();

                    if self.frame_stack.index().is_none() {
                        return Ok(match completed {
                            CompletedFrame::Call(range) => {
                                FrameResult::Call(CallOutcome::new(interpreter_result, range))
                            }
                            CompletedFrame::Create(addr) => FrameResult::Create(
                                CreateOutcome::new(interpreter_result, Some(addr)),
                            ),
                        });
                    }

                    let parent = self.frame_stack.get();
                    match completed {
                        CompletedFrame::Call(range) => {
                            parent.apply_call_return::<_, ContextDbError<CTX>>(
                                &mut self.ctx,
                                interpreter_result,
                                range,
                                true,
                            )?;
                        }
                        CompletedFrame::Create(addr) => {
                            parent.apply_create_return::<_, ContextDbError<CTX>>(
                                &mut self.ctx,
                                interpreter_result,
                                Some(addr),
                            )?;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn exec_subcall_in_place<CTX, INSP, I, P>(
    evm: &mut Evm<CTX, INSP, I, P, EthFrame<EthInterpreter>>,
    inputs: Box<CallInputs>,
) -> Result<(), ContextDbError<CTX>>
where
    CTX: ContextTr,
    I: InstructionProvider<Context = CTX, InterpreterTypes = EthInterpreter>,
    P: PrecompileProvider<CTX, Output = InterpreterResult>,
{
    let depth = evm.frame_stack.get().depth + 1;
    if depth > CALL_STACK_LIMIT as usize {
        let gas = Gas::new_with_regular_gas_and_reservoir(inputs.gas_limit, inputs.reservoir);
        return evm.frame_stack.get().apply_call_return::<_, ContextDbError<CTX>>(
            &mut evm.ctx,
            InterpreterResult {
                result: InstructionResult::CallTooDeep,
                gas,
                output: Bytes::new(),
            },
            inputs.return_memory_offset,
            false,
        );
    }

    let checkpoint = evm.ctx.journal_mut().checkpoint();

    if let CallValue::Transfer(value) = inputs.value {
        if let Some(err) = evm.ctx.journal_mut().transfer_loaded(
            inputs.caller,
            inputs.target_address,
            value,
        ) {
            evm.ctx.journal_mut().checkpoint_revert(checkpoint);
            let gas = Gas::new_with_regular_gas_and_reservoir(inputs.gas_limit, inputs.reservoir);
            return evm.frame_stack.get().apply_call_return::<_, ContextDbError<CTX>>(
                &mut evm.ctx,
                InterpreterResult {
                    result: err.into(),
                    gas,
                    output: Bytes::new(),
                },
                inputs.return_memory_offset,
                false,
            );
        }
    }

    if let Some(result) = evm
        .precompiles
        .run(&mut evm.ctx, &inputs)
        .map_err(ContextDbError::<CTX>::from_string)?
    {
        if result.result.is_ok() {
            evm.ctx.journal_mut().checkpoint_commit();
        } else {
            evm.ctx.journal_mut().checkpoint_revert(checkpoint);
        }
        return evm.frame_stack.get().apply_call_return::<_, ContextDbError<CTX>>(
            &mut evm.ctx,
            result,
            inputs.return_memory_offset,
            false,
        );
    }

    if inputs.known_bytecode.1.is_empty() {
        evm.ctx.journal_mut().checkpoint_commit();
        let gas = Gas::new_with_regular_gas_and_reservoir(inputs.gas_limit, inputs.reservoir);
        return evm.frame_stack.get().apply_call_return::<_, ContextDbError<CTX>>(
            &mut evm.ctx,
            InterpreterResult {
                result: InstructionResult::Stop,
                gas,
                output: Bytes::new(),
            },
            inputs.return_memory_offset,
            false,
        );
    }

    let memory = evm.frame_stack.get().interpreter.memory.new_child_context();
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
    let spec_id = evm.ctx.cfg().spec().into();

    let mut new_frame = evm.frame_stack.get_next();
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
    // SAFETY: `token` was produced by `evm.frame_stack.get_next()`.
    unsafe { evm.frame_stack.push(token) };
    Ok(())
}

#[cold]
#[inline(never)]
fn exec_subcreate_in_place<CTX, INSP, I, P>(
    evm: &mut Evm<CTX, INSP, I, P, EthFrame<EthInterpreter>>,
    inputs: Box<CreateInputs>,
) -> Result<(), ContextDbError<CTX>>
where
    CTX: ContextTr,
    I: InstructionProvider<Context = CTX, InterpreterTypes = EthInterpreter>,
    P: PrecompileProvider<CTX, Output = InterpreterResult>,
{
    let (depth, memory) = {
        let parent = evm.frame_stack.get();
        (
            parent.depth + 1,
            parent.interpreter.memory.new_child_context(),
        )
    };
    let new_frame = evm.frame_stack.get_next();
    match EthFrame::make_create_frame::<CTX, ContextDbError<CTX>>(
        new_frame,
        &mut evm.ctx,
        depth,
        memory,
        inputs,
    )? {
        ItemOrResult::Item(token) => {
            // SAFETY: `token` was produced by `evm.frame_stack.get_next()`.
            unsafe { evm.frame_stack.push(token) };
        }
        ItemOrResult::Result(FrameResult::Create(outcome)) => {
            evm.frame_stack.get().apply_create_return::<_, ContextDbError<CTX>>(
                &mut evm.ctx,
                outcome.result,
                outcome.address,
            )?;
        }
        ItemOrResult::Result(FrameResult::Call(_)) => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{ExecuteEvm, MainBuilder, MainContext};
    use bytecode::{opcode::*, Bytecode};
    use context::{Context, TxEnv};
    use database::InMemoryDB;
    use primitives::{address, hardfork::SpecId, StorageKey, TxKind, U256};
    use state::AccountInfo;
    use std::vec::Vec;

    #[test]
    fn in_place_exec_loop_handles_precompile_empty_call_revert_and_create() {
        let caller = address!("2000000000000000000000000000000000000000");
        let entry = address!("1000000000000000000000000000000000000001");
        let reverter = address!("1000000000000000000000000000000000000002");
        let empty = address!("1000000000000000000000000000000000000003");

        let reverter_code = Bytecode::new_legacy(
            [PUSH1, 0xbb, PUSH1, 0x02, SSTORE, PUSH1, 0x00, PUSH1, 0x00, REVERT].into(),
        );

        let mut code = Vec::new();
        // 1. SSTORE(slot 1, 0xaa)
        code.extend_from_slice(&[PUSH1, 0xaa, PUSH1, 0x01, SSTORE]);
        // 2. CALL reverter (returns 0; sub-frame SSTORE must revert)
        code.extend_from_slice(&[PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH20]);
        code.extend_from_slice(reverter.as_slice());
        code.extend_from_slice(&[PUSH2, 0xc3, 0x50, CALL, PUSH1, 0x05, SSTORE]);
        // 3. CALL empty account with 100 wei (returns 1)
        code.extend_from_slice(&[PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH1, 0, PUSH1, 100, PUSH20]);
        code.extend_from_slice(empty.as_slice());
        code.extend_from_slice(&[PUSH2, 0xc3, 0x50, CALL, PUSH1, 0x06, SSTORE]);
        // 4. STATICCALL identity precompile (0x04) on 0x11223344, store returned word in slot 3
        code.extend_from_slice(&[
            PUSH4, 0x11, 0x22, 0x33, 0x44, PUSH1, 0, MSTORE, PUSH1, 4, PUSH1, 32, PUSH1, 4, PUSH1,
            28, PUSH1, 4, PUSH2, 0xc3, 0x50, STATICCALL, POP, PUSH1, 32, MLOAD, PUSH1, 0x03,
            SSTORE,
        ]);
        // 5. CREATE deploying 1-byte STOP ([0x00]), store created address in slot 4
        code.extend_from_slice(&[
            PUSH10, 0x60, 0x00, 0x60, 0x00, 0x53, 0x60, 0x01, 0x60, 0x00, 0xf3, PUSH1, 64, MSTORE,
            PUSH1, 10, PUSH1, 86, PUSH1, 0, CREATE, PUSH1, 0x04, SSTORE, STOP,
        ]);

        let mut db = InMemoryDB::default();
        db.insert_account_info(
            caller,
            AccountInfo {
                balance: U256::from(10_000_000_000u64),
                nonce: 0,
                ..Default::default()
            },
        );
        db.insert_account_info(
            entry,
            AccountInfo {
                balance: U256::from(1000),
                nonce: 1,
                code_hash: Bytecode::new_legacy(code.clone().into()).hash_slow(),
                code: Some(Bytecode::new_legacy(code.into())),
                account_id: None,
            },
        );
        db.insert_account_info(
            reverter,
            AccountInfo {
                balance: U256::ZERO,
                nonce: 1,
                code_hash: reverter_code.hash_slow(),
                code: Some(reverter_code),
                account_id: None,
            },
        );

        let mut evm = Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.set_spec_and_mainnet_gas_params(SpecId::PRAGUE))
            .with_db(db)
            .build_mainnet();

        let res = evm
            .transact(
                TxEnv::builder()
                    .gas_limit(1_000_000)
                    .caller(caller)
                    .kind(TxKind::Call(entry))
                    .build()
                    .unwrap(),
            )
            .unwrap();
        assert!(res.result.is_success());

        let entry_acc = &res.state[&entry];
        assert_eq!(entry_acc.storage[&StorageKey::from(1)].present_value, U256::from(0xaa));
        assert_eq!(entry_acc.storage[&StorageKey::from(5)].present_value, U256::ZERO);
        assert_eq!(entry_acc.storage[&StorageKey::from(6)].present_value, U256::from(1));
        let expected_id = U256::from(0x1122_3344u64) << (28 * 8);
        assert_eq!(entry_acc.storage[&StorageKey::from(3)].present_value, expected_id);

        assert_eq!(res.state[&empty].info.balance, U256::from(100));
        assert_eq!(entry_acc.info.balance, U256::from(900));
        assert_eq!(
            res.state[&reverter]
                .storage
                .get(&StorageKey::from(2))
                .map(|s| s.present_value),
            Some(U256::ZERO)
        );

        let created_addr = entry.create(1);
        assert_eq!(
            entry_acc.storage[&StorageKey::from(4)].present_value,
            U256::from_be_slice(created_addr.as_slice())
        );
        assert_eq!(res.state[&created_addr].info.nonce, 1);
        assert_eq!(
            res.state[&created_addr].info.code.as_ref().unwrap().original_byte_slice(),
            &[0x00]
        );
    }
}
