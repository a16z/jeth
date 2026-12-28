use crate::{
    instructions::InstructionProvider, item_or_result::FrameInitOrResult, EthFrame, FrameResult,
    ItemOrResult, PrecompileProvider,
};
use auto_impl::auto_impl;
use context::{ContextTr, Database, Evm, FrameStack};
use context_interface::context::ContextError;
use interpreter::{
    interpreter::EthInterpreter, interpreter_action::FrameInit, InterpreterAction,
    InterpreterResult,
};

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

    #[doc(hidden)]
    #[inline]
    fn frame_step(
        &mut self,
    ) -> Result<Option<<Self::Frame as FrameTr>::FrameResult>, ContextDbError<Self::Context>> {
        let result = match self.frame_run()? {
            ItemOrResult::Item(init) => match self.frame_init(init)? {
                ItemOrResult::Item(_) => return Ok(None),
                ItemOrResult::Result(result) => result,
            },
            ItemOrResult::Result(result) => result,
        };
        self.frame_return_result(result)
    }
}

#[inline(always)]
fn run_top_frame<CTX, INSP, I, P>(
    evm: &mut Evm<CTX, INSP, I, P, EthFrame<EthInterpreter>>,
) -> InterpreterAction
where
    CTX: ContextTr,
    I: InstructionProvider<Context = CTX, InterpreterTypes = EthInterpreter>,
{
    let frame = evm.frame_stack.get();
    frame
        .interpreter
        .run_plain(evm.instruction.instruction_table(), &mut evm.ctx)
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
        let action = run_top_frame(self);
        self.frame_stack
            .get()
            .process_next_action(&mut self.ctx, action)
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
    fn frame_step(
        &mut self,
    ) -> Result<Option<<Self::Frame as FrameTr>::FrameResult>, ContextDbError<Self::Context>> {
        let action = run_top_frame(self);
        EthFrame::step_action_in_place::<CTX, P, ContextDbError<CTX>>(
            &mut self.frame_stack,
            &mut self.ctx,
            &mut self.precompiles,
            action,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::{ExecuteEvm, MainBuilder, MainContext};
    use bytecode::{opcode::*, Bytecode};
    use context::{Context, TxEnv};
    use database::InMemoryDB;
    use primitives::{
        address, constants::CALL_STACK_LIMIT, hardfork::SpecId, Address, StorageKey, TxKind,
        KECCAK_EMPTY, U256,
    };
    use state::AccountInfo;
    use std::vec::Vec;

    fn emit_push_u32(code: &mut Vec<u8>, val: u32) {
        code.push(PUSH4);
        code.extend_from_slice(&val.to_be_bytes());
    }

    fn emit_push_addr(code: &mut Vec<u8>, addr: Address) {
        code.push(PUSH20);
        code.extend_from_slice(addr.as_slice());
    }

    fn emit_mstore_u32(code: &mut Vec<u8>, offset: u8, val: u32) {
        emit_push_u32(code, val);
        code.extend_from_slice(&[PUSH1, offset, MSTORE]);
    }

    fn emit_sstore(code: &mut Vec<u8>, slot: u8) {
        code.extend_from_slice(&[PUSH1, slot, SSTORE]);
    }

    struct CallSpec {
        gas: u32,
        target: Address,
        value: u32,
        args: (u8, u8),
        ret: (u8, u8),
    }

    fn emit_call(code: &mut Vec<u8>, spec: CallSpec) {
        code.extend_from_slice(&[
            PUSH1,
            spec.ret.1,
            PUSH1,
            spec.ret.0,
            PUSH1,
            spec.args.1,
            PUSH1,
            spec.args.0,
        ]);
        emit_push_u32(code, spec.value);
        emit_push_addr(code, spec.target);
        emit_push_u32(code, spec.gas);
        code.push(CALL);
    }

    fn emit_identity_call(
        code: &mut Vec<u8>,
        payload: u32,
        in_word_off: u8,
        out_off: u8,
        gas: u32,
    ) {
        emit_mstore_u32(code, in_word_off, payload);
        let identity = address!("0000000000000000000000000000000000000004");
        code.extend_from_slice(&[
            PUSH1,
            4,
            PUSH1,
            out_off,
            PUSH1,
            4,
            PUSH1,
            in_word_off + 28,
        ]);
        emit_push_addr(code, identity);
        emit_push_u32(code, gas);
        code.push(STATICCALL);
    }

    fn insert_contract(db: &mut InMemoryDB, addr: Address, balance: u64, nonce: u64, raw: Vec<u8>) {
        let code = Bytecode::new_legacy(raw.into());
        db.insert_account_info(
            addr,
            AccountInfo {
                balance: U256::from(balance),
                nonce,
                code_hash: code.hash_slow(),
                code: Some(code),
                account_id: None,
            },
        );
    }

    #[test]
    fn in_place_exec_loop_handles_precompile_empty_call_revert_and_create() {
        let caller = address!("2000000000000000000000000000000000000000");
        let entry = address!("1000000000000000000000000000000000000001");
        let reverter = address!("1000000000000000000000000000000000000002");
        let empty = address!("1000000000000000000000000000000000000003");

        let reverter_code = std::vec![
            PUSH1, 0xbb, PUSH1, 0x02, SSTORE, PUSH1, 0x00, PUSH1, 0x00, REVERT,
        ];
        let deploy_stop_initcode: [u8; 10] = [
            PUSH1, 0x00, PUSH1, 0x00, MSTORE8, PUSH1, 0x01, PUSH1, 0x00, RETURN,
        ];

        let mut code = Vec::new();
        code.extend_from_slice(&[PUSH1, 0xaa]);
        emit_sstore(&mut code, 0x01);

        emit_call(
            &mut code,
            CallSpec {
                gas: 50_000,
                target: reverter,
                value: 0,
                args: (0, 0),
                ret: (0, 0),
            },
        );
        emit_sstore(&mut code, 0x05);

        emit_call(
            &mut code,
            CallSpec {
                gas: 50_000,
                target: empty,
                value: 100,
                args: (0, 0),
                ret: (0, 0),
            },
        );
        emit_sstore(&mut code, 0x06);

        emit_identity_call(&mut code, 0x1122_3344, 0, 32, 50_000);
        code.extend_from_slice(&[POP, PUSH1, 32, MLOAD]);
        emit_sstore(&mut code, 0x03);

        code.push(PUSH10);
        code.extend_from_slice(&deploy_stop_initcode);
        code.extend_from_slice(&[
            PUSH1, 64, MSTORE, PUSH1, 10, PUSH1, 86, PUSH1, 0, CREATE,
        ]);
        emit_sstore(&mut code, 0x04);
        code.push(STOP);

        let mut db = InMemoryDB::default();
        db.insert_account_info(
            caller,
            AccountInfo {
                balance: U256::from(10_000_000_000u64),
                nonce: 0,
                ..Default::default()
            },
        );
        insert_contract(&mut db, entry, 1000, 1, code);
        insert_contract(&mut db, reverter, 0, 1, reverter_code);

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

    #[test]
    fn in_place_subcall_handles_depth_funds_and_failed_precompile_returns() {
        let caller = address!("2000000000000000000000000000000000000010");
        let entry = address!("1000000000000000000000000000000000000011");
        let recurse = address!("1000000000000000000000000000000000000012");
        let recipient = address!("1000000000000000000000000000000000000013");
        let blake2f = address!("0000000000000000000000000000000000000009");

        let child_gas: u32 = 200_000;
        let depth_sentinel: u32 = 0xdead_beef;
        let funds_sentinel: u32 = 0xcafe_babe;
        let precompile_sentinel: u32 = 0xface_feed;

        let mut recurse_code = Vec::new();
        recurse_code.extend_from_slice(&[PUSH1, 0, CALLDATALOAD, DUP1, ISZERO]);
        let jump_patch = recurse_code.len() + 1;
        recurse_code.extend_from_slice(&[PUSH2, 0, 0, JUMPI]);
        recurse_code.extend_from_slice(&[
            PUSH1, 1, SWAP1, SUB, PUSH1, 0, MSTORE, PUSH1, 0, PUSH1, 0, PUSH1, 32, PUSH1, 0,
            PUSH1, 0, ADDRESS, GAS, CALL, POP, STOP,
        ]);
        let base_pc = recurse_code.len();
        recurse_code[jump_patch..jump_patch + 2].copy_from_slice(&(base_pc as u16).to_be_bytes());
        recurse_code.extend_from_slice(&[JUMPDEST, POP]);
        emit_mstore_u32(&mut recurse_code, 32, depth_sentinel);
        recurse_code.push(GAS);
        emit_call(
            &mut recurse_code,
            CallSpec {
                gas: child_gas,
                target: recipient,
                value: 10,
                args: (0, 0),
                ret: (32, 32),
            },
        );
        recurse_code.push(GAS);
        recurse_code.extend_from_slice(&[SWAP1]);
        emit_sstore(&mut recurse_code, 1);
        recurse_code.extend_from_slice(&[SWAP1, SUB]);
        emit_sstore(&mut recurse_code, 4);
        recurse_code.push(RETURNDATASIZE);
        emit_sstore(&mut recurse_code, 2);
        recurse_code.extend_from_slice(&[PUSH1, 32, MLOAD]);
        emit_sstore(&mut recurse_code, 3);
        recurse_code.extend_from_slice(&[PUSH1, 1]);
        emit_sstore(&mut recurse_code, 5);
        recurse_code.push(STOP);

        let mut entry_code = Vec::new();
        emit_push_u32(&mut entry_code, (CALL_STACK_LIMIT - 1) as u32);
        entry_code.extend_from_slice(&[
            PUSH1, 0, MSTORE, PUSH1, 0, PUSH1, 0, PUSH1, 32, PUSH1, 0, PUSH1, 0,
        ]);
        emit_push_addr(&mut entry_code, recurse);
        entry_code.extend_from_slice(&[GAS, CALL]);
        emit_sstore(&mut entry_code, 1);

        emit_identity_call(&mut entry_code, 0x1111_2222, 0, 32, 50_000);
        emit_sstore(&mut entry_code, 2);
        entry_code.extend_from_slice(&[PUSH1, 32, MLOAD]);
        emit_sstore(&mut entry_code, 3);

        emit_identity_call(&mut entry_code, 0x3333_4444, 0, 32, 50_000);
        entry_code.push(POP);
        entry_code.push(RETURNDATASIZE);
        emit_sstore(&mut entry_code, 10);
        emit_mstore_u32(&mut entry_code, 64, funds_sentinel);
        entry_code.push(GAS);
        emit_call(
            &mut entry_code,
            CallSpec {
                gas: child_gas,
                target: recipient,
                value: 5_000,
                args: (0, 0),
                ret: (64, 32),
            },
        );
        entry_code.push(GAS);
        entry_code.push(SWAP1);
        emit_sstore(&mut entry_code, 11);
        entry_code.extend_from_slice(&[SWAP1, SUB]);
        emit_sstore(&mut entry_code, 14);
        entry_code.push(RETURNDATASIZE);
        emit_sstore(&mut entry_code, 12);
        entry_code.extend_from_slice(&[PUSH1, 64, MLOAD]);
        emit_sstore(&mut entry_code, 13);
        emit_identity_call(&mut entry_code, 0x5555_6666, 0, 32, 50_000);
        emit_sstore(&mut entry_code, 15);
        entry_code.extend_from_slice(&[PUSH1, 32, MLOAD]);
        emit_sstore(&mut entry_code, 16);

        emit_identity_call(&mut entry_code, 0x7777_8888, 0, 32, 50_000);
        entry_code.push(POP);
        entry_code.push(RETURNDATASIZE);
        emit_sstore(&mut entry_code, 20);
        emit_mstore_u32(&mut entry_code, 96, precompile_sentinel);
        entry_code.push(GAS);
        emit_call(
            &mut entry_code,
            CallSpec {
                gas: child_gas,
                target: blake2f,
                value: 50,
                args: (0, 0),
                ret: (96, 32),
            },
        );
        entry_code.push(GAS);
        entry_code.push(SWAP1);
        emit_sstore(&mut entry_code, 21);
        entry_code.extend_from_slice(&[SWAP1, SUB]);
        emit_sstore(&mut entry_code, 24);
        entry_code.push(RETURNDATASIZE);
        emit_sstore(&mut entry_code, 22);
        entry_code.extend_from_slice(&[PUSH1, 96, MLOAD]);
        emit_sstore(&mut entry_code, 23);
        emit_identity_call(&mut entry_code, 0x9999_aaaa, 0, 32, 50_000);
        emit_sstore(&mut entry_code, 25);
        entry_code.extend_from_slice(&[PUSH1, 32, MLOAD]);
        emit_sstore(&mut entry_code, 26);
        entry_code.push(STOP);

        let mut db = InMemoryDB::default();
        db.insert_account_info(
            caller,
            AccountInfo {
                balance: U256::from(10_000_000_000u64),
                nonce: 0,
                ..Default::default()
            },
        );
        insert_contract(&mut db, entry, 1_000, 1, entry_code);
        insert_contract(&mut db, recurse, 100, 1, recurse_code);
        db.insert_account_info(
            recipient,
            AccountInfo {
                balance: U256::from(1),
                nonce: 0,
                ..Default::default()
            },
        );

        let tx_gas_limit = 50_000_000_000_000u64;
        let mut evm = Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.set_spec_and_mainnet_gas_params(SpecId::PRAGUE))
            .modify_block_chained(|b| {
                b.gas_limit = tx_gas_limit;
                b.basefee = 0;
            })
            .with_db(db)
            .build_mainnet();

        let res = evm
            .transact(
                TxEnv::builder()
                    .gas_limit(tx_gas_limit)
                    .gas_price(0)
                    .caller(caller)
                    .kind(TxKind::Call(entry))
                    .build()
                    .unwrap(),
            )
            .unwrap();
        assert!(res.result.is_success());

        let rec = &res.state[&recurse];
        assert_eq!(rec.storage[&StorageKey::from(5)].present_value, U256::from(1));
        assert_eq!(rec.storage[&StorageKey::from(1)].present_value, U256::ZERO);
        assert_eq!(rec.storage[&StorageKey::from(2)].present_value, U256::ZERO);
        assert_eq!(
            rec.storage[&StorageKey::from(3)].present_value,
            U256::from(depth_sentinel)
        );
        assert!(rec.storage[&StorageKey::from(4)].present_value < U256::from(50_000));

        let ent = &res.state[&entry];
        assert_eq!(ent.storage[&StorageKey::from(1)].present_value, U256::from(1));
        assert_eq!(ent.storage[&StorageKey::from(2)].present_value, U256::from(1));
        assert_eq!(
            ent.storage[&StorageKey::from(3)].present_value,
            U256::from(0x1111_2222u64) << (28 * 8)
        );

        assert_eq!(ent.storage[&StorageKey::from(10)].present_value, U256::from(4));
        assert_eq!(ent.storage[&StorageKey::from(11)].present_value, U256::ZERO);
        assert_eq!(ent.storage[&StorageKey::from(12)].present_value, U256::ZERO);
        assert_eq!(
            ent.storage[&StorageKey::from(13)].present_value,
            U256::from(funds_sentinel)
        );
        assert!(ent.storage[&StorageKey::from(14)].present_value < U256::from(50_000));
        assert_eq!(ent.storage[&StorageKey::from(15)].present_value, U256::from(1));
        assert_eq!(
            ent.storage[&StorageKey::from(16)].present_value,
            U256::from(0x5555_6666u64) << (28 * 8)
        );

        assert_eq!(ent.storage[&StorageKey::from(20)].present_value, U256::from(4));
        assert_eq!(ent.storage[&StorageKey::from(21)].present_value, U256::ZERO);
        assert_eq!(ent.storage[&StorageKey::from(22)].present_value, U256::ZERO);
        assert_eq!(
            ent.storage[&StorageKey::from(23)].present_value,
            U256::from(precompile_sentinel)
        );
        assert!(ent.storage[&StorageKey::from(24)].present_value >= U256::from(child_gas));
        assert_eq!(ent.storage[&StorageKey::from(25)].present_value, U256::from(1));
        assert_eq!(
            ent.storage[&StorageKey::from(26)].present_value,
            U256::from(0x9999_aaaau64) << (28 * 8)
        );

        assert_eq!(ent.info.balance, U256::from(1_000));
        assert_eq!(rec.info.balance, U256::from(100));
        assert_eq!(res.state[&recipient].info.balance, U256::from(1));
        assert_eq!(
            res.state
                .get(&blake2f)
                .map(|a| a.info.balance)
                .unwrap_or_default(),
            U256::ZERO
        );
    }

    #[test]
    fn in_place_subcreate_handles_insufficient_balance_and_reverted_initcode() {
        let caller = address!("2000000000000000000000000000000000000020");
        let parent = address!("1000000000000000000000000000000000000021");

        let deploy_stop_initcode: [u8; 10] = [
            PUSH1, 0x00, PUSH1, 0x00, MSTORE8, PUSH1, 0x01, PUSH1, 0x00, RETURN,
        ];
        let reverting_initcode: [u8; 18] = [
            PUSH1, 0xbb, PUSH1, 0x01, SSTORE, PUSH4, 0xde, 0xad, 0xc0, 0xde, PUSH1, 0x00, MSTORE,
            PUSH1, 0x04, PUSH1, 28, REVERT,
        ];

        let mut code = Vec::new();
        emit_mstore_u32(&mut code, 0, 0x1122_3344);

        emit_identity_call(&mut code, 0xaa55_aa55, 32, 32, 50_000);
        code.push(POP);
        code.push(RETURNDATASIZE);
        emit_sstore(&mut code, 10);

        code.push(PUSH10);
        code.extend_from_slice(&deploy_stop_initcode);
        code.extend_from_slice(&[PUSH1, 64, MSTORE, PUSH1, 10, PUSH1, 86]);
        emit_push_u32(&mut code, 5_000);
        code.push(CREATE);
        emit_sstore(&mut code, 1);
        code.push(RETURNDATASIZE);
        emit_sstore(&mut code, 2);

        code.push(PUSH18);
        code.extend_from_slice(&reverting_initcode);
        code.extend_from_slice(&[PUSH1, 128, MSTORE, PUSH1, 18, PUSH1, 142]);
        emit_push_u32(&mut code, 250);
        code.push(CREATE);
        emit_sstore(&mut code, 3);
        code.push(RETURNDATASIZE);
        emit_sstore(&mut code, 4);

        code.extend_from_slice(&[
            PUSH1, 0, PUSH1, 160, MSTORE, PUSH1, 4, PUSH1, 0, PUSH1, 160, RETURNDATACOPY, PUSH1,
            160, MLOAD,
        ]);
        emit_sstore(&mut code, 5);

        code.extend_from_slice(&[PUSH1, 0, MLOAD]);
        emit_sstore(&mut code, 6);

        emit_mstore_u32(&mut code, 192, 0x9988_7766);
        code.extend_from_slice(&[PUSH1, 192, MLOAD, PUSH1, 1, ADD]);
        emit_sstore(&mut code, 7);
        code.push(STOP);

        let mut db = InMemoryDB::default();
        db.insert_account_info(
            caller,
            AccountInfo {
                balance: U256::from(10_000_000_000u64),
                nonce: 0,
                ..Default::default()
            },
        );
        insert_contract(&mut db, parent, 1_000, 1, code);

        let mut evm = Context::mainnet()
            .modify_cfg_chained(|cfg| cfg.set_spec_and_mainnet_gas_params(SpecId::PRAGUE))
            .with_db(db)
            .build_mainnet();

        let res = evm
            .transact(
                TxEnv::builder()
                    .gas_limit(1_000_000)
                    .caller(caller)
                    .kind(TxKind::Call(parent))
                    .build()
                    .unwrap(),
            )
            .unwrap();
        assert!(res.result.is_success());

        let parent_acc = &res.state[&parent];
        assert_eq!(parent_acc.storage[&StorageKey::from(10)].present_value, U256::from(4));
        assert_eq!(parent_acc.storage[&StorageKey::from(1)].present_value, U256::ZERO);
        assert_eq!(parent_acc.storage[&StorageKey::from(2)].present_value, U256::ZERO);
        assert_eq!(parent_acc.storage[&StorageKey::from(3)].present_value, U256::ZERO);
        assert_eq!(parent_acc.storage[&StorageKey::from(4)].present_value, U256::from(4));
        assert_eq!(
            parent_acc.storage[&StorageKey::from(5)].present_value,
            U256::from(0xdead_c0deu64) << (28 * 8)
        );
        assert_eq!(
            parent_acc.storage[&StorageKey::from(6)].present_value,
            U256::from(0x1122_3344u64)
        );
        assert_eq!(
            parent_acc.storage[&StorageKey::from(7)].present_value,
            U256::from(0x9988_7767u64)
        );
        assert_eq!(parent_acc.info.balance, U256::from(1_000));
        assert_eq!(parent_acc.info.nonce, 2);

        let attempted = parent.create(1);
        if let Some(acc) = res.state.get(&attempted) {
            assert_eq!(acc.info.balance, U256::ZERO);
            assert_eq!(acc.info.nonce, 0);
            assert_eq!(acc.info.code_hash, KECCAK_EMPTY);
            assert!(acc.info.code.as_ref().is_none_or(|c| c.is_empty()));
            assert!(
                acc.storage
                    .get(&StorageKey::from(1))
                    .is_none_or(|s| s.present_value.is_zero())
            );
        }
        assert!(!res.state.contains_key(&parent.create(2)));
    }
}
