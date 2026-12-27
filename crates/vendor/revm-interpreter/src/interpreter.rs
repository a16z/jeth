//! Core interpreter implementation and components.

/// Extended bytecode functionality.
pub mod ext_bytecode;
mod input;
mod loop_control;
mod return_data;
mod runtime_flags;
mod shared_memory;
mod stack;
pub(crate) mod words;

use context_interface::cfg::GasParams;
// re-exports
pub use ext_bytecode::ExtBytecode;
pub use input::InputsImpl;
pub use return_data::ReturnDataImpl;
pub use runtime_flags::RuntimeFlags;
pub use shared_memory::{num_words, resize_memory, SharedMemory};
pub(crate) use shared_memory::{memory_fits_byte, memory_fits_word};
pub use stack::{Stack, STACK_LIMIT};

// imports
use crate::{
    host::DummyHost, instruction_context::InstructionContext, interpreter_types::*, Gas, Host,
    InstructionResult, InstructionTable, InterpreterAction,
};
use bytecode::Bytecode;
use primitives::{hardfork::SpecId, Bytes};

/// Type-erased pointer slot holding `&mut H` (thin or fat) while `run_plain`, `step`, or
/// `with_host` is active. Always null outside those calls; `Clone` resets to null.
#[repr(C)]
pub(crate) struct HostPtr([*mut (); 2]);

// SAFETY: `HostPtr` is null outside an active `&mut Interpreter` call; while non-null, the
// enclosing `Interpreter` is exclusively borrowed on the calling thread.
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl Default for HostPtr {
    #[inline]
    fn default() -> Self {
        Self::null()
    }
}

impl Clone for HostPtr {
    #[inline]
    fn clone(&self) -> Self {
        Self::null()
    }
}

impl core::fmt::Debug for HostPtr {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("<host>")
    }
}

impl HostPtr {
    #[inline]
    pub(crate) const fn null() -> Self {
        Self([core::ptr::null_mut(); 2])
    }

    #[inline(always)]
    fn raw_copy(&self) -> Self {
        Self(self.0)
    }

    #[inline(always)]
    pub(crate) fn from_mut<H: ?Sized>(host: &mut H) -> Self {
        const {
            assert!(core::mem::size_of::<*mut H>() <= core::mem::size_of::<Self>());
            assert!(core::mem::align_of::<*mut H>() <= core::mem::align_of::<Self>());
        }
        let mut raw = Self::null();
        let ptr: *mut H = host;
        // SAFETY: size and alignment of `*mut H` fit inside `HostPtr`, verified above.
        unsafe {
            core::ptr::write((&raw mut raw.0).cast::<*mut H>(), ptr);
        }
        raw
    }

    #[inline(always)]
    pub(crate) unsafe fn as_ptr<H: ?Sized>(&self) -> *mut H {
        const {
            assert!(core::mem::size_of::<*mut H>() <= core::mem::size_of::<Self>());
            assert!(core::mem::align_of::<*mut H>() <= core::mem::align_of::<Self>());
        }
        // SAFETY: caller guarantees `self` holds a live `*mut H` written by `from_mut::<H>`.
        unsafe { core::ptr::read((&raw const self.0).cast::<*mut H>()) }
    }
}

struct HostGuard<'a, IW: InterpreterTypes> {
    interpreter: &'a mut Interpreter<IW>,
    prev: HostPtr,
}

impl<'a, IW: InterpreterTypes> HostGuard<'a, IW> {
    #[inline(always)]
    fn new<H: ?Sized>(interpreter: &'a mut Interpreter<IW>, host: &mut H) -> Self {
        let prev = interpreter.host.raw_copy();
        interpreter.host = HostPtr::from_mut(host);
        Self { interpreter, prev }
    }
}

impl<IW: InterpreterTypes> Drop for HostGuard<'_, IW> {
    #[inline(always)]
    fn drop(&mut self) {
        self.interpreter.host = self.prev.raw_copy();
    }
}

/// Main interpreter structure that contains all components defined in [`InterpreterTypes`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Interpreter<WIRE: InterpreterTypes = EthInterpreter> {
    /// Bytecode being executed.
    pub bytecode: WIRE::Bytecode,
    /// Gas tracking for execution costs.
    pub gas: Gas,
    /// EVM stack for computation.
    pub stack: WIRE::Stack,
    /// Buffer for return data from calls.
    pub return_data: WIRE::ReturnData,
    /// EVM memory for data storage.
    pub memory: WIRE::Memory,
    /// Input data for current execution context.
    pub input: WIRE::Input,
    /// Runtime flags controlling execution behavior.
    pub runtime_flag: WIRE::RuntimeFlag,
    /// Extended functionality and customizations.
    pub extend: WIRE::Extend,
    #[cfg(feature = "push-jump-fusion")]
    #[cfg_attr(feature = "serde", serde(skip))]
    // Word-sized 0/1 flag avoids sub-word guest loads in each PUSH2.
    pub(crate) fuse_push_jumps: u64,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) host: HostPtr,
}

impl<EXT: Default> Interpreter<EthInterpreter<EXT>> {
    /// Create new interpreter
    pub fn new(
        memory: SharedMemory,
        bytecode: ExtBytecode,
        input: InputsImpl,
        is_static: bool,
        spec_id: SpecId,
        gas_limit: u64,
    ) -> Self {
        Self::new_inner(
            Stack::new(),
            memory,
            bytecode,
            input,
            is_static,
            spec_id,
            gas_limit,
        )
    }

    /// Create a new interpreter with default extended functionality.
    pub fn default_ext() -> Self {
        Self::do_default(Stack::new(), SharedMemory::new())
    }

    /// Create a new invalid interpreter.
    pub fn invalid() -> Self {
        Self::do_default(Stack::invalid(), SharedMemory::invalid())
    }

    fn do_default(stack: Stack, memory: SharedMemory) -> Self {
        Self::new_inner(
            stack,
            memory,
            ExtBytecode::default(),
            InputsImpl::default(),
            false,
            SpecId::default(),
            u64::MAX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        stack: Stack,
        memory: SharedMemory,
        bytecode: ExtBytecode,
        input: InputsImpl,
        is_static: bool,
        spec_id: SpecId,
        gas_limit: u64,
    ) -> Self {
        Self {
            bytecode,
            gas: Gas::new(gas_limit),
            stack,
            return_data: Default::default(),
            memory,
            input,
            runtime_flag: RuntimeFlags { is_static, spec_id },
            extend: Default::default(),
            #[cfg(feature = "push-jump-fusion")]
            fuse_push_jumps: 0,
            host: HostPtr::null(),
        }
    }

    /// Clears and reinitializes the interpreter with new parameters.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn clear(
        &mut self,
        memory: SharedMemory,
        bytecode: ExtBytecode,
        input: InputsImpl,
        is_static: bool,
        spec_id: SpecId,
        gas_limit: u64,
        reservoir_remaining_gas: u64,
    ) {
        let Self {
            bytecode: bytecode_ref,
            gas,
            stack,
            return_data,
            memory: memory_ref,
            input: input_ref,
            runtime_flag,
            extend,
            #[cfg(feature = "push-jump-fusion")]
            fuse_push_jumps,
            host,
        } = self;
        #[cfg(feature = "push-jump-fusion")]
        {
            *fuse_push_jumps = 0;
        }
        *host = HostPtr::null();
        *bytecode_ref = bytecode;
        *gas = Gas::new_with_regular_gas_and_reservoir(gas_limit, reservoir_remaining_gas);
        if stack.capacity() == 0 {
            *stack = Stack::new();
        } else {
            stack.clear();
        }
        return_data.0.clear();
        *memory_ref = memory;
        *input_ref = input;
        *runtime_flag = RuntimeFlags { spec_id, is_static };
        *extend = EXT::default();
    }

    /// Sets the bytecode that is going to be executed
    pub fn with_bytecode(mut self, bytecode: Bytecode) -> Self {
        self.bytecode = ExtBytecode::new(bytecode);
        self
    }
}

impl Default for Interpreter<EthInterpreter> {
    fn default() -> Self {
        Self::default_ext()
    }
}

/// Default types for Ethereum interpreter.
#[derive(Debug)]
pub struct EthInterpreter<EXT = (), MG = SharedMemory> {
    _phantom: core::marker::PhantomData<fn() -> (EXT, MG)>,
}

impl<EXT> InterpreterTypes for EthInterpreter<EXT> {
    type Stack = Stack;
    type Memory = SharedMemory;
    type Bytecode = ExtBytecode;
    type ReturnData = ReturnDataImpl;
    type Input = InputsImpl;
    type RuntimeFlag = RuntimeFlags;
    type Extend = EXT;
    type Output = InterpreterAction;
}

impl<IW: InterpreterTypes> Interpreter<IW> {
    /// Performs EVM memory resize.
    #[inline]
    #[must_use]
    pub fn resize_memory(&mut self, gas_params: &GasParams, offset: usize, len: usize) -> bool {
        if let Err(result) = resize_memory(&mut self.gas, &mut self.memory, gas_params, offset, len)
        {
            let _ = self.halt(result);
            return false;
        }
        true
    }

    /// Takes the next action from the control and returns it.
    #[inline]
    pub fn take_next_action(&mut self) -> InterpreterAction {
        core::mem::take(self.bytecode.action()).expect("Interpreter to set action")
    }

    /// Halt the interpreter with the given result.
    ///
    /// This will set the action to [`InterpreterAction::Return`] and set the gas to the current gas.
    /// Returns the null [`Ip`] that stops the run loop; instructions return it directly.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt(&mut self, result: InstructionResult) -> Ip {
        self.bytecode
            .set_action(InterpreterAction::new_halt(result, self.gas));
        // Opaque null: if callers could see the constant they would materialise it after the
        // call instead of tail-calling, which puts a `ra` spill/reload on every instruction's
        // hot path.
        core::hint::black_box(core::ptr::null())
    }

    /// Halt the interpreter with the given result.
    ///
    /// This will set the action to [`InterpreterAction::Return`] and set the gas to the current gas.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_fatal(&mut self) -> Ip {
        self.halt(InstructionResult::FatalExternalError)
    }

    /// Halt the interpreter with an out-of-gas error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_oog(&mut self) -> Ip {
        self.gas.spend_all();
        self.halt(InstructionResult::OutOfGas)
    }

    /// Halt the interpreter with an out-of-gas error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_memory_oog(&mut self) -> Ip {
        self.halt(InstructionResult::MemoryOOG)
    }

    /// Halt the interpreter with an out-of-gas error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_memory_limit_oog(&mut self) -> Ip {
        self.halt(InstructionResult::MemoryLimitOOG)
    }

    /// Halt the interpreter with and overflow error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_overflow(&mut self) -> Ip {
        self.halt(InstructionResult::StackOverflow)
    }

    /// Halt the interpreter with and underflow error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_underflow(&mut self) -> Ip {
        self.halt(InstructionResult::StackUnderflow)
    }

    /// Halt the interpreter with and not activated error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn halt_not_activated(&mut self) -> Ip {
        self.halt(InstructionResult::NotActivated)
    }

    /// Yields the frame at `ip`: persists `ip` so the frame resumes at the next instruction,
    /// sets `action`, and returns the null [`Ip`] that stops the run loop.
    ///
    /// Like the `halt*` helpers, this produces the null [`Ip`] that stops the run loop.
    #[inline]
    #[must_use]
    pub fn set_action_at(&mut self, ip: Ip, action: InterpreterAction) -> Ip {
        self.bytecode.set_ip(ip);
        self.bytecode.set_action(action);
        core::ptr::null()
    }

    /// Return with the given output.
    ///
    /// This will set the action to [`InterpreterAction::Return`] and set the gas to the current gas.
    pub fn return_with_output(&mut self, output: Bytes) {
        self.bytecode.set_action(InterpreterAction::new_return(
            InstructionResult::Return,
            output,
            self.gas,
        ));
    }

    /// Runs `f` with `host` installed in this interpreter's context slot.
    #[inline]
    pub fn with_host<H: ?Sized, R>(
        &mut self,
        host: &mut H,
        f: impl FnOnce(InstructionContext<'_, H, IW>) -> R,
    ) -> R {
        let guard = HostGuard::new(self, host);
        // SAFETY: `guard` installed `host` and keeps it live until `f` returns.
        let context = unsafe { InstructionContext::from_installed(guard.interpreter) };
        f(context)
    }

    /// Executes the instruction at the persisted instruction pointer and persists the next one.
    ///
    /// Single-step entry for inspectors (`revm_inspector::inspect_instructions`); the run loop
    /// ([`run_plain`](Self::run_plain)) keeps the pointer in a register instead.
    #[inline]
    pub fn step<H: Host + ?Sized>(
        &mut self,
        instruction_table: &InstructionTable<IW, H>,
        host: &mut H,
    ) {
        let guard = HostGuard::new(self, host);
        #[cfg(feature = "push-jump-fusion")]
        {
            guard.interpreter.fuse_push_jumps = 0;
        }
        let ip = guard.interpreter.bytecode.ip();
        // SAFETY: In analysis we are doing padding of bytecode so that we are sure that last
        // byte instruction is STOP so we are safe to just increment program_counter bcs on last instruction
        // it will do noop and just stop execution of this contract
        let (opcode, ip) = unsafe { (*ip, ip.add(1)) };
        // Persist the incremented pointer first so `pc()` after a halt is the byte after the opcode.
        guard.interpreter.bytecode.set_ip(ip);

        let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };

        // SAFETY: `guard` installed `host` for the duration of this call.
        let context = unsafe { InstructionContext::from_installed(guard.interpreter) };
        let next = instruction.execute(ip, context);
        if !next.is_null() {
            guard.interpreter.bytecode.set_ip(next);
        }
    }

    /// Executes the instruction at the current instruction pointer.
    ///
    /// Internally it will increment instruction pointer by one.
    ///
    /// This uses dummy Host.
    #[inline]
    pub fn step_dummy(&mut self, instruction_table: &InstructionTable<IW, DummyHost>) {
        self.step(instruction_table, &mut DummyHost::default());
    }

    /// Executes the interpreter until it returns or stops.
    ///
    /// The instruction pointer lives in a register for the whole run: it is loaded from the
    /// bytecode once (where the frame starts or resumes) and persisted only when the frame
    /// yields ([`set_action_at`](Self::set_action_at)).
    #[inline]
    pub fn run_plain<H: Host + ?Sized>(
        &mut self,
        instruction_table: &InstructionTable<IW, H>,
        host: &mut H,
    ) -> InterpreterAction {
        let guard = HostGuard::new(self, host);
        #[cfg(feature = "push-jump-fusion")]
        {
            guard.interpreter.fuse_push_jumps =
                u64::from(crate::instructions::fusion::matches(instruction_table));
        }
        let mut ip = guard.interpreter.bytecode.ip();
        loop {
            // SAFETY: analysed bytecode is padded with STOP, so `ip` stays inside it (see `step`).
            let (opcode, next) = unsafe { (*ip, ip.add(1)) };
            let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };
            // SAFETY: `guard` installed `host` for the duration of this loop.
            let context = unsafe { InstructionContext::from_installed(guard.interpreter) };
            ip = instruction.execute(next, context);
            if ip.is_null() {
                break;
            }
        }
        #[cfg(feature = "push-jump-fusion")]
        {
            guard.interpreter.fuse_push_jumps = 0;
        }
        guard.interpreter.take_next_action()
    }
}

/* used for cargo asm
pub fn asm_step(
    interpreter: &mut Interpreter<EthInterpreter>,
    instruction_table: &InstructionTable<EthInterpreter, DummyHost>,
    host: &mut DummyHost,
) {
    interpreter.step(instruction_table, host);
}

pub fn asm_run(
    interpreter: &mut Interpreter<EthInterpreter>,
    instruction_table: &InstructionTable<EthInterpreter, DummyHost>,
    host: &mut DummyHost,
) {
    interpreter.run_plain(instruction_table, host);
}
*/

/// The result of an interpreter operation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(::serde::Serialize, ::serde::Deserialize))]
pub struct InterpreterResult {
    /// The result of the instruction execution.
    pub result: InstructionResult,
    /// The output of the instruction execution.
    pub output: Bytes,
    /// The gas usage information.
    pub gas: Gas,
}

impl InterpreterResult {
    /// Returns a new `InterpreterResult` with the given values.
    pub fn new(result: InstructionResult, output: Bytes, gas: Gas) -> Self {
        Self {
            result,
            output,
            gas,
        }
    }

    /// Returns a new `InterpreterResult` for an out-of-gas error with the given gas limit.
    pub fn new_oog(gas_limit: u64) -> Self {
        Self {
            result: InstructionResult::OutOfGas,
            output: Bytes::default(),
            gas: Gas::new_spent(gas_limit),
        }
    }

    /// Returns whether the instruction result is a success.
    #[inline]
    pub const fn is_ok(&self) -> bool {
        self.result.is_ok()
    }

    /// Returns whether the instruction result is a revert.
    #[inline]
    pub const fn is_revert(&self) -> bool {
        self.result.is_revert()
    }

    /// Returns whether the instruction result is an error.
    #[inline]
    pub const fn is_error(&self) -> bool {
        self.result.is_error()
    }
}

// Special implementation for types where Output can be created from InterpreterAction
impl<IW: InterpreterTypes> Interpreter<IW>
where
    IW::Output: From<InterpreterAction>,
{
    /// Takes the next action from the control and returns it as the specific Output type.
    #[inline]
    pub fn take_next_action_as_output(&mut self) -> IW::Output {
        From::from(self.take_next_action())
    }

    /// Executes the interpreter until it returns or stops, returning the specific Output type.
    #[inline]
    pub fn run_plain_as_output<H: Host + ?Sized>(
        &mut self,
        instruction_table: &InstructionTable<IW, H>,
        host: &mut H,
    ) -> IW::Output {
        From::from(self.run_plain(instruction_table, host))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(feature = "serde")]
    fn test_interpreter_serde() {
        use super::*;
        use bytecode::Bytecode;
        use primitives::Bytes;

        let bytecode = Bytecode::new_raw(Bytes::from(&[0x60, 0x00, 0x60, 0x00, 0x01][..]));
        let interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(bytecode),
            InputsImpl::default(),
            false,
            SpecId::default(),
            u64::MAX,
        );

        let serialized = serde_json::to_string_pretty(&interpreter).unwrap();
        let deserialized: Interpreter<EthInterpreter> = serde_json::from_str(&serialized).unwrap();

        assert_eq!(
            interpreter.bytecode.pc(),
            deserialized.bytecode.pc(),
            "Program counter should be preserved"
        );
    }
}

#[test]
fn test_mstore_big_offset_memory_oog() {
    use super::*;
    use crate::{host::DummyHost, instructions::instruction_table};
    use bytecode::Bytecode;
    use primitives::Bytes;

    let code = Bytes::from(
        &[
            0x60, 0x00, // PUSH1 0x00
            0x61, 0x27, 0x10, // PUSH2 0x2710  (10,000)
            0x52, // MSTORE
            0x00, // STOP
        ][..],
    );
    let bytecode = Bytecode::new_raw(code);

    let mut interpreter = Interpreter::<EthInterpreter>::new(
        SharedMemory::new(),
        ExtBytecode::new(bytecode),
        InputsImpl::default(),
        false,
        SpecId::default(),
        1000,
    );

    let table = instruction_table::<EthInterpreter, DummyHost>();
    let mut host = DummyHost::default();
    let action = interpreter.run_plain(&table, &mut host);

    assert!(action.is_return());
    assert_eq!(
        action.instruction_result(),
        Some(InstructionResult::MemoryOOG)
    );
}

#[test]
#[cfg(feature = "memory_limit")]
fn test_mstore_big_offset_memory_limit_oog() {
    use super::*;
    use crate::{host::DummyHost, instructions::instruction_table};
    use bytecode::Bytecode;
    use primitives::Bytes;

    let code = Bytes::from(
        &[
            0x60, 0x00, // PUSH1 0x00
            0x61, 0x27, 0x10, // PUSH2 0x2710  (10,000)
            0x52, // MSTORE
            0x00, // STOP
        ][..],
    );
    let bytecode = Bytecode::new_raw(code);

    let mut interpreter = Interpreter::<EthInterpreter>::new(
        SharedMemory::new_with_memory_limit(1000),
        ExtBytecode::new(bytecode),
        InputsImpl::default(),
        false,
        SpecId::default(),
        100000,
    );

    let table = instruction_table::<EthInterpreter, DummyHost>();
    let mut host = DummyHost::default();
    let action = interpreter.run_plain(&table, &mut host);

    assert!(action.is_return());
    assert_eq!(
        action.instruction_result(),
        Some(InstructionResult::MemoryLimitOOG)
    );
}
