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

pub(crate) struct HostGuard<'a, IW: InterpreterTypes> {
    pub(crate) interpreter: &'a mut Interpreter<IW>,
    prev: HostPtr,
}

impl<'a, IW: InterpreterTypes> HostGuard<'a, IW> {
    #[inline(always)]
    pub(crate) fn new<H: ?Sized>(interpreter: &'a mut Interpreter<IW>, host: &mut H) -> Self {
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

/// Mutable view of an [`Interpreter`]'s execution fields during instruction dispatch.
///
/// Exposes every public execution field without exposing `&mut Interpreter`, so safe code
/// inside an instruction or `with_host` callback cannot replace or swap the enclosing
/// interpreter or overwrite its scoped host slot.
#[derive(Debug)]
pub struct InterpreterMut<'a, WIRE: InterpreterTypes = EthInterpreter> {
    /// Bytecode being executed.
    pub bytecode: &'a mut WIRE::Bytecode,
    /// Gas tracking for execution costs.
    pub gas: &'a mut Gas,
    /// EVM stack for computation.
    pub stack: &'a mut WIRE::Stack,
    /// Buffer for return data from calls.
    pub return_data: &'a mut WIRE::ReturnData,
    /// EVM memory for data storage.
    pub memory: &'a mut WIRE::Memory,
    /// Input data for current execution context.
    pub input: &'a mut WIRE::Input,
    /// Runtime flags controlling execution behavior.
    pub runtime_flag: &'a mut WIRE::RuntimeFlag,
    /// Extended functionality and customizations.
    pub extend: &'a mut WIRE::Extend,
    #[cfg(feature = "push-jump-fusion")]
    pub(crate) fuse_push_jumps: &'a mut u64,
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
            host: _,
        } = self;
        #[cfg(feature = "push-jump-fusion")]
        {
            *fuse_push_jumps = 0;
        }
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

#[cold]
#[inline(never)]
#[must_use]
fn halt_parts<BC: LoopControl>(bytecode: &mut BC, gas: &Gas, result: InstructionResult) -> Ip {
    bytecode.set_action(InterpreterAction::new_halt(result, *gas));
    // Opaque null: if callers could see the constant they would materialise it after the
    // call instead of tail-calling, which puts a `ra` spill/reload on every instruction's
    // hot path.
    core::hint::black_box(core::ptr::null())
}

#[cold]
#[inline(never)]
#[must_use]
fn halt_oog_parts<BC: LoopControl>(bytecode: &mut BC, gas: &mut Gas) -> Ip {
    gas.spend_all();
    halt_parts(bytecode, gas, InstructionResult::OutOfGas)
}

#[cold]
#[inline(never)]
#[must_use]
fn halt_underflow_parts<BC: LoopControl>(bytecode: &mut BC, gas: &Gas) -> Ip {
    halt_parts(bytecode, gas, InstructionResult::StackUnderflow)
}

#[cold]
#[inline(never)]
#[must_use]
fn halt_overflow_parts<BC: LoopControl>(bytecode: &mut BC, gas: &Gas) -> Ip {
    halt_parts(bytecode, gas, InstructionResult::StackOverflow)
}

impl<IW: InterpreterTypes> InterpreterMut<'_, IW> {
    /// Returns the active EVM specification ID.
    #[inline(always)]
    pub fn spec_id(&self) -> SpecId {
        self.runtime_flag.spec_id()
    }

    /// Performs EVM memory resize.
    #[inline]
    #[must_use]
    pub fn resize_memory(&mut self, gas_params: &GasParams, offset: usize, len: usize) -> bool {
        if let Err(result) = resize_memory(self.gas, self.memory, gas_params, offset, len) {
            let _ = self.halt(result);
            return false;
        }
        true
    }

    /// Halts the interpreter with `result`.
    #[inline(always)]
    #[must_use]
    pub fn halt(&mut self, result: InstructionResult) -> Ip {
        halt_parts(self.bytecode, self.gas, result)
    }

    /// Halts the interpreter with a fatal external error.
    #[inline(always)]
    #[must_use]
    pub fn halt_fatal(&mut self) -> Ip {
        halt_parts(
            self.bytecode,
            self.gas,
            InstructionResult::FatalExternalError,
        )
    }

    /// Halts the interpreter with an out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_oog(&mut self) -> Ip {
        halt_oog_parts(self.bytecode, self.gas)
    }

    /// Halts the interpreter with a memory out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_memory_oog(&mut self) -> Ip {
        halt_parts(self.bytecode, self.gas, InstructionResult::MemoryOOG)
    }

    /// Halts the interpreter with a memory-limit out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_memory_limit_oog(&mut self) -> Ip {
        halt_parts(self.bytecode, self.gas, InstructionResult::MemoryLimitOOG)
    }

    /// Halts the interpreter with a stack overflow error.
    #[inline(always)]
    #[must_use]
    pub fn halt_overflow(&mut self) -> Ip {
        halt_overflow_parts(self.bytecode, self.gas)
    }

    /// Halts the interpreter with a stack underflow error.
    #[inline(always)]
    #[must_use]
    pub fn halt_underflow(&mut self) -> Ip {
        halt_underflow_parts(self.bytecode, self.gas)
    }

    /// Halts the interpreter with a not-activated error.
    #[inline(always)]
    #[must_use]
    pub fn halt_not_activated(&mut self) -> Ip {
        halt_parts(self.bytecode, self.gas, InstructionResult::NotActivated)
    }

    /// Yields the frame at `ip` with `action` and returns the null [`Ip`] that stops the run loop.
    #[inline]
    #[must_use]
    pub fn set_action_at(&mut self, ip: Ip, action: InterpreterAction) -> Ip {
        self.bytecode.set_ip(ip);
        self.bytecode.set_action(action);
        core::ptr::null()
    }

    /// Sets the return action with `output` and the current gas state.
    pub fn return_with_output(&mut self, output: Bytes) {
        self.bytecode.set_action(InterpreterAction::new_return(
            InstructionResult::Return,
            output,
            *self.gas,
        ));
    }
}

impl<IW: InterpreterTypes> Interpreter<IW> {
    /// Returns a mutable view of the interpreter's execution fields.
    #[inline(always)]
    pub fn as_mut_parts(&mut self) -> InterpreterMut<'_, IW> {
        InterpreterMut {
            bytecode: &mut self.bytecode,
            gas: &mut self.gas,
            stack: &mut self.stack,
            return_data: &mut self.return_data,
            memory: &mut self.memory,
            input: &mut self.input,
            runtime_flag: &mut self.runtime_flag,
            extend: &mut self.extend,
            #[cfg(feature = "push-jump-fusion")]
            fuse_push_jumps: &mut self.fuse_push_jumps,
        }
    }

    /// Returns the active EVM specification ID.
    #[inline(always)]
    pub fn spec_id(&self) -> SpecId {
        self.runtime_flag.spec_id()
    }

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
    #[inline(always)]
    #[must_use]
    pub fn halt(&mut self, result: InstructionResult) -> Ip {
        halt_parts(&mut self.bytecode, &self.gas, result)
    }

    /// Halt the interpreter with the given result.
    ///
    /// This will set the action to [`InterpreterAction::Return`] and set the gas to the current gas.
    #[inline(always)]
    #[must_use]
    pub fn halt_fatal(&mut self) -> Ip {
        halt_parts(
            &mut self.bytecode,
            &self.gas,
            InstructionResult::FatalExternalError,
        )
    }

    /// Halt the interpreter with an out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_oog(&mut self) -> Ip {
        halt_oog_parts(&mut self.bytecode, &mut self.gas)
    }

    /// Halt the interpreter with an out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_memory_oog(&mut self) -> Ip {
        halt_parts(&mut self.bytecode, &self.gas, InstructionResult::MemoryOOG)
    }

    /// Halt the interpreter with an out-of-gas error.
    #[inline(always)]
    #[must_use]
    pub fn halt_memory_limit_oog(&mut self) -> Ip {
        halt_parts(
            &mut self.bytecode,
            &self.gas,
            InstructionResult::MemoryLimitOOG,
        )
    }

    /// Halt the interpreter with and overflow error.
    #[inline(always)]
    #[must_use]
    pub fn halt_overflow(&mut self) -> Ip {
        halt_overflow_parts(&mut self.bytecode, &self.gas)
    }

    /// Halt the interpreter with and underflow error.
    #[inline(always)]
    #[must_use]
    pub fn halt_underflow(&mut self) -> Ip {
        halt_underflow_parts(&mut self.bytecode, &self.gas)
    }

    /// Halt the interpreter with and not activated error.
    #[inline(always)]
    #[must_use]
    pub fn halt_not_activated(&mut self) -> Ip {
        halt_parts(
            &mut self.bytecode,
            &self.gas,
            InstructionResult::NotActivated,
        )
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

    /// Runs `f` with `host` installed on this interpreter for the duration of the call.
    #[inline]
    pub fn with_host<H: ?Sized, R>(
        &mut self,
        host: &mut H,
        f: impl FnOnce(InstructionContext<'_, H, IW>) -> R,
    ) -> R {
        let guard = HostGuard::new(self, host);
        // SAFETY: `guard` installed `host` and restores the previous slot on return or unwind.
        f(unsafe { InstructionContext::from_installed(guard.interpreter) })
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
        #[cfg(feature = "push-jump-fusion")]
        {
            self.fuse_push_jumps = 0;
        }
        let ip = self.bytecode.ip();
        // SAFETY: In analysis we are doing padding of bytecode so that we are sure that last
        // byte instruction is STOP so we are safe to just increment program_counter bcs on last instruction
        // it will do noop and just stop execution of this contract
        let (opcode, ip) = unsafe { (*ip, ip.add(1)) };
        // Persist the incremented pointer first so `pc()` after a halt is the byte after the opcode.
        self.bytecode.set_ip(ip);

        let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };

        let next = {
            let guard = HostGuard::new(self, host);
            // SAFETY: `guard` installed `host` for the duration of this call.
            let context = unsafe { InstructionContext::from_installed(guard.interpreter) };
            instruction.execute(ip, context)
        };
        if !next.is_null() {
            self.bytecode.set_ip(next);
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
        #[cfg(all(
            target_arch = "riscv64",
            target_os = "none",
            feature = "push-jump-fusion",
            not(feature = "jolt-byte-swap")
        ))]
        {
            crate::instructions::threaded::run_threaded(self, instruction_table, host);
            self.take_next_action()
        }
        #[cfg(not(all(
            target_arch = "riscv64",
            target_os = "none",
            feature = "push-jump-fusion",
            not(feature = "jolt-byte-swap")
        )))]
        {
            #[cfg(feature = "push-jump-fusion")]
            {
                self.fuse_push_jumps =
                    u64::from(crate::instructions::fusion::matches(instruction_table));
            }
            let mut ip = self.bytecode.ip();
            let guard = HostGuard::new(self, host);
            loop {
                // SAFETY: analysed bytecode is padded with STOP, so `ip` stays inside it (see `step`).
                let (opcode, next) = unsafe { (*ip, ip.add(1)) };
                let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };
                // SAFETY: `guard` keeps `host` installed for the whole loop.
                let context = unsafe { InstructionContext::from_installed(&mut *guard.interpreter) };
                ip = instruction.execute(next, context);
                if ip.is_null() {
                    break;
                }
            }
            drop(guard);
            #[cfg(feature = "push-jump-fusion")]
            {
                self.fuse_push_jumps = 0;
            }
            self.take_next_action()
        }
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

#[test]
fn test_with_host_survives_field_replace_and_swap() {
    use primitives::U256;

    let mut interp1 = Interpreter::<EthInterpreter>::default();
    assert!(interp1.stack.push(U256::from(11)));
    let mut host1 = 42u64;

    interp1.with_host(&mut host1, |mut ctx| {
        let parts = ctx.interpreter();
        *parts.bytecode = ExtBytecode::default();
        *parts.gas = Gas::new(0);
        *parts.stack = Stack::new();
        *parts.return_data = ReturnDataImpl::default();
        *parts.memory = SharedMemory::new();
        *parts.input = InputsImpl::default();
        *parts.runtime_flag = RuntimeFlags::default();
        let (interp, host) = ctx.split_mut();
        assert!(interp.stack.is_empty());
        *host += 1;
        let (_, host) = ctx.split();
        *host += 2;
    });
    assert_eq!(host1, 45);
    assert!(interp1.stack.is_empty());

    assert!(interp1.stack.push(U256::from(1)));
    let mut interp2 = Interpreter::<EthInterpreter>::default();
    assert!(interp2.stack.push(U256::from(2)));
    let mut host2 = std::string::String::from("ok");

    interp1.with_host(&mut host1, |mut ctx1| {
        interp2.with_host(&mut host2, |mut ctx2| {
            core::mem::swap(ctx1.interpreter().stack, ctx2.interpreter().stack);
            let (i1, h1) = ctx1.split();
            let (i2, h2) = ctx2.split();
            assert_eq!(i1.stack.data(), &[U256::from(2)]);
            assert_eq!(i2.stack.data(), &[U256::from(1)]);
            *h1 += 10;
            h2.push('!');
        });
    });
    assert_eq!(host1, 55);
    assert_eq!(host2, "ok!");
    assert_eq!(interp1.stack.data(), &[U256::from(2)]);
    assert_eq!(interp2.stack.data(), &[U256::from(1)]);
}

#[cfg(feature = "std")]
#[test]
fn test_with_host_restores_interpreter_on_unwind() {
    use primitives::U256;

    let mut interp = Interpreter::<EthInterpreter>::default();
    let mut host = 7u64;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        interp.with_host(&mut host, |mut ctx| {
            assert!(ctx.interpreter().stack.push(U256::from(99)));
            panic!("intentional unwind");
        });
    }));
    assert!(res.is_err());
    assert_eq!(interp.stack.data(), &[U256::from(99)]);
}

#[test]
fn test_mstore_and_mstore8_high_limb_offset_invalid_operand_oog() {
    use crate::{host::DummyHost, instructions::instruction_table};
    use bytecode::{opcode::*, Bytecode};
    use primitives::{Bytes, U256};

    let table = instruction_table::<EthInterpreter, DummyHost>();
    let offset = U256::from(1u128 << 64);

    for op in [MSTORE, MSTORE8] {
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(&[op, STOP]))),
            InputsImpl::default(),
            false,
            SpecId::default(),
            100_000,
        );
        assert!(interpreter.stack.push(U256::from(0x42)));
        assert!(interpreter.stack.push(offset));

        let action = interpreter.run_plain(&table, &mut DummyHost::default());
        assert_eq!(
            action.instruction_result(),
            Some(InstructionResult::InvalidOperandOOG)
        );
        assert!(interpreter.stack.is_empty());
        assert_eq!(interpreter.memory.len(), 0);
    }
}

#[test]
fn test_memory_boundary_oog_without_writes() {
    use crate::{host::DummyHost, instructions::instruction_table};
    use bytecode::{opcode::*, Bytecode};
    use primitives::{Bytes, U256};

    let table = instruction_table::<EthInterpreter, DummyHost>();
    let sentinel = U256::from_be_bytes([0xA5; 32]);

    // First MSTORE at 0 costs 3 (static) + 3 (1 word expansion) = 6 gas.
    // Leaving 3 more gas (9 total) gives only static gas for the second op.
    let run_after_one_word = |second_op: u8, stack_args: &[U256]| {
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(&[
                MSTORE, second_op, STOP,
            ]))),
            InputsImpl::default(),
            false,
            SpecId::default(),
            9,
        );
        for &arg in stack_args {
            assert!(interpreter.stack.push(arg));
        }
        assert!(interpreter.stack.push(sentinel));
        assert!(interpreter.stack.push(U256::ZERO));
        let action = interpreter.run_plain(&table, &mut DummyHost::default());
        (action, interpreter)
    };

    let (action, interp) = run_after_one_word(MLOAD, &[U256::from(1)]);
    assert_eq!(action.instruction_result(), Some(InstructionResult::MemoryOOG));
    assert_eq!(interp.memory.len(), 32);

    let (action, interp) = run_after_one_word(MSTORE, &[U256::MAX, U256::from(1)]);
    assert_eq!(action.instruction_result(), Some(InstructionResult::MemoryOOG));
    assert_eq!(interp.memory.len(), 32);
    assert_eq!(&*interp.memory.slice_len(0, 32), &[0xA5; 32]);

    let (action, interp) = run_after_one_word(MSTORE8, &[U256::from(0xFF), U256::from(32)]);
    assert_eq!(action.instruction_result(), Some(InstructionResult::MemoryOOG));
    assert_eq!(interp.memory.len(), 32);
    assert_eq!(&*interp.memory.slice_len(0, 32), &[0xA5; 32]);

    // In-bounds final byte/word within the already-paid word still succeed with 3 gas.
    let (action, interp) = run_after_one_word(MSTORE8, &[U256::from(0x11), U256::from(31)]);
    assert_eq!(action.instruction_result(), Some(InstructionResult::Stop));
    assert_eq!(interp.memory.len(), 32);
    assert_eq!(interp.memory.get_byte(31), 0x11);
}
