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
pub(crate) use shared_memory::resize_memory_cached;
pub use shared_memory::{num_words, resize_memory, SharedMemory};
pub use stack::{Stack, STACK_LIMIT};

// imports
use crate::{
    host::DummyHost, instruction_context::InstructionContext, interpreter_types::*, Gas, Host,
    InstructionResult, InstructionTable, InterpreterAction,
};
use bytecode::Bytecode;
use primitives::{hardfork::SpecId, Bytes};

// Keep the classifier; memory kernels synchronize before cold expansion.
macro_rules! cached_dispatch {
    (memory::mload, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure mload, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (memory::mstore, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure mstore, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::caller, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure caller, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::callvalue, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure callvalue, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::calldatasize, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure calldatasize, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::returndatasize, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure returndatasize, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::gas, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure gas, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (system::calldataload, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure calldataload, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (control::jump, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure jump, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (control::jumpi, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure jumpi, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (arithmetic::add, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure add, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (arithmetic::sub, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure sub, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (arithmetic::mul, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure mul, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (arithmetic::div, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure div, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::lt, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure lt, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::gt, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure gt, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::eq, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure eq, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::iszero, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure iszero, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::bitand, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure bitand, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::bitor, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure bitor, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::bitxor, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure bitxor, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::slt, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure slt, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::sgt, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure sgt, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::not, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure not, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::shl, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure shl, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (bitwise::shr, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure shr, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (stack::pop, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure pop, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (stack::push0, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure push0, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (control::jumpdest, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@pure jumpdest, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (stack::push::<$n:literal>, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@generic push::<$n>, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (stack::dup::<$n:literal>, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@generic dup::<$n>, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (stack::swap::<$n:literal>, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => { cached_dispatch!(@generic swap::<$n>, $ip, $interpreter, $host, $remaining, $stack, $table) };
    (@pure $name:ident, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => {
        crate::instructions::cached::$name::<true, _, _>($ip, InstructionContext {
            interpreter: &mut *$interpreter, host: &mut *$host,
        }, $remaining, Some(&mut *$stack))
    };
    (@generic $name:ident::<$n:literal>, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => {
        crate::instructions::cached::$name::<$n, true, _, _>($ip, InstructionContext {
            interpreter: &mut *$interpreter, host: &mut *$host,
        }, $remaining, Some(&mut *$stack))
    };
    ($module:ident::$name:ident $(::<$n:literal>)?, $ip:expr, $interpreter:expr, $host:expr, $remaining:expr, $stack:expr, $table:expr) => {{
        let cache = $remaining;
        core::mem::swap(&mut $interpreter.stack, &mut *$stack);
        $interpreter.gas.set_remaining(*cache);
        let next = crate::instructions::$module::$name $(::<$n, _, _>)?($ip, InstructionContext {
            interpreter: &mut *$interpreter, host: &mut *$host,
        });
        *cache = $interpreter.gas.remaining();
        if (*cache as i64) < 0 && !next.is_null() {
            return $interpreter.run_plain_inner::<_, false>($table, $host, next);
        }
        core::mem::swap(&mut $interpreter.stack, &mut *$stack);
        crate::instructions::cached::Flow::from_ip(next)
    }};
}

// Keep the identity checks and direct calls tied to the same opcode list.
macro_rules! inline_dispatch {
    ($wire:ident; $( $opcode:ident => $module:ident::$name:ident $(::<$n:literal>)? ),+ $(,)?) => {
        /// Executes until halt or yield, specializing only canonical instruction tables.
        #[inline]
        pub fn run_plain<H: Host + ?Sized>(
            &mut self,
            instruction_table: &InstructionTable<$wire, H>,
            host: &mut H,
        ) -> InterpreterAction {
            use bytecode::opcode::*;
            let canonical = true $( && instruction_table[$opcode as usize].is(
                crate::Instruction::new(crate::instructions::$module::$name $(::<$n, $wire, H>)?)
            ))+;
            // The fused handlers replace three table entries, so `canonical`
            // is false with them installed and the plain loop runs.
            #[cfg(feature = "push-jump-fusion")]
            {
                self.fuse_push_jumps =
                    u64::from(crate::instructions::fusion::matches(instruction_table));
            }
            let ip = self.bytecode.ip();
            let action = if canonical && self.gas.remaining() <= i64::MAX as u64 {
                self.run_plain_action::<H, true>(instruction_table, host, ip)
            } else {
                self.run_plain_action::<H, false>(instruction_table, host, ip)
            };
            #[cfg(feature = "push-jump-fusion")]
            {
                self.fuse_push_jumps = 0;
            }
            action
        }

        // Extract the large action after the loop. Its return destination
        // need not occupy a register throughout every opcode dispatch.
        #[inline(always)]
        fn run_plain_action<H: Host + ?Sized, const INLINE: bool>(
            &mut self, instruction_table: &InstructionTable<$wire, H>,
            host: &mut H, ip: Ip,
        ) -> InterpreterAction {
            self.run_plain_inner::<H, INLINE>(instruction_table, host, ip);
            self.take_next_action()
        }

        #[inline(never)]
        fn run_plain_inner<H: Host + ?Sized, const INLINE: bool>(
            &mut self,
            instruction_table: &InstructionTable<$wire, H>,
            host: &mut H,
            mut ip: Ip,
        ) {
            use bytecode::opcode::*;
            if !INLINE {
                return self.run_plain_uncached(instruction_table, host, ip);
            }
            let Some(mut stack) = self.stack.take_for_run() else {
                return self.run_plain_uncached(instruction_table, host, ip);
            };
            // Select ownership once. Pure kernels receive a known Some borrow,
            // so no optional-stack tag is tested inside the opcode loop.
            let mut remaining = self.gas.remaining();
            loop {
                // SAFETY: analysed bytecode is padded with STOP, as in `step`.
                let (opcode, next) = unsafe { (*ip, ip.add(1)) };
                let flow = match opcode {
                    JUMP if INLINE => {
                        match cached_dispatch!(control::jump, next, self, host, &mut remaining, &mut stack, instruction_table) {
                            crate::instructions::cached::Flow::Continue(target) => {
                                // Validated unconditional jumps execute the original
                                // destination kernel, preserving its separate gas check.
                                // SAFETY: successful JUMP checked a real JUMPDEST;
                                // analysed bytecode has a readable successor.
                                cached_dispatch!(control::jumpdest, unsafe { target.add(1) }, self, host, &mut remaining, &mut stack, instruction_table)
                            }
                            halt => halt,
                        }
                    }
                    JUMPI if INLINE => {
                        match cached_dispatch!(control::jumpi, next, self, host, &mut remaining, &mut stack, instruction_table) {
                            crate::instructions::cached::Flow::Continue(target) if target != next => {
                                // Validated conditional jumps execute the original
                                // destination kernel, preserving its separate gas check.
                                // SAFETY: a non-fallthrough JUMPI checked a real JUMPDEST;
                                // analysed bytecode has a readable successor.
                                cached_dispatch!(control::jumpdest, unsafe { target.add(1) }, self, host, &mut remaining, &mut stack, instruction_table)
                            }
                            halt => halt,
                        }
                    }
                    PUSH2 if INLINE => {
                        // PUSH2 with a following JUMP or JUMPI runs as one step when
                        // all of its parts succeed; otherwise nothing has changed and
                        // the ordinary PUSH2 kernel runs.
                        let fused = crate::instructions::cached::push2_jump(
                            next,
                            InstructionContext { interpreter: &mut *self, host: &mut *host },
                            &mut remaining,
                            &mut stack,
                        );
                        match fused {
                            Some(flow) => flow,
                            None => cached_dispatch!(
                                stack::push::<2>, next, self, host,
                                &mut remaining, &mut stack, instruction_table
                            ),
                        }
                    }
                    $( $opcode if INLINE => cached_dispatch!($module::$name $(::<$n>)?, next, self, host, &mut remaining, &mut stack, instruction_table), )+
                    _ => {
                        let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };
                        core::mem::swap(&mut self.stack, &mut stack);
                        if INLINE { self.gas.set_remaining(remaining); }
                        let next = instruction.execute(next, InstructionContext { interpreter: self, host });
                        if INLINE {
                            remaining = self.gas.remaining();
                            if (remaining as i64) < 0 && !next.is_null() {
                                return self.run_plain_inner::<H, false>(instruction_table, host, next);
                            }
                        }
                        core::mem::swap(&mut self.stack, &mut stack);
                        crate::instructions::cached::Flow::from_ip(next)
                    }
                };
                match flow {
                    crate::instructions::cached::Flow::Continue(next) => ip = next,
                    // Failures synchronized before constructing the action. OOG
                    // has spent the gas; never restore the old local budget.
                    crate::instructions::cached::Flow::Halt(_) => break,
                }
            }
            self.stack = stack;
        }

        #[inline(always)]
        fn run_plain_uncached<H: Host + ?Sized>(
            &mut self, instruction_table: &InstructionTable<$wire, H>,
            host: &mut H, mut ip: Ip,
        ) {
            loop {
                // SAFETY: the same analysed-bytecode padding contract as step.
                let (opcode, next) = unsafe { (*ip, ip.add(1)) };
                let instruction = unsafe { instruction_table.get_unchecked(opcode as usize) };
                ip = instruction.execute(next, InstructionContext { interpreter: self, host });
                if ip.is_null() { break; }
            }

        }
    };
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
        } = self;
        #[cfg(feature = "push-jump-fusion")]
        {
            *fuse_push_jumps = 0;
        }
        *bytecode_ref = bytecode;
        *gas = Gas::new_with_regular_gas_and_reservoir(gas_limit, reservoir_remaining_gas);
        if stack.data().capacity() == 0 {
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

        let context = InstructionContext {
            interpreter: self,
            host,
        };
        let next = instruction.execute(ip, context);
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

    inline_dispatch!(IW;
        KECCAK256 => system::keccak256,
        MUL => arithmetic::mul,
        DIV => arithmetic::div,
        SIGNEXTEND => arithmetic::signextend,
        SLT => bitwise::slt,
        SGT => bitwise::sgt,
        OR => bitwise::bitor,
        XOR => bitwise::bitxor,
        NOT => bitwise::not,
        SHL => bitwise::shl,
        SHR => bitwise::shr,
        CALLER => system::caller,
        CALLVALUE => system::callvalue,
        CALLDATALOAD => system::calldataload,
        CALLDATASIZE => system::calldatasize,
        RETURNDATASIZE => system::returndatasize,
        GAS => system::gas,
        STOP => control::stop,
        ADD => arithmetic::add,
        SUB => arithmetic::sub,
        LT => bitwise::lt,
        GT => bitwise::gt,
        EQ => bitwise::eq,
        ISZERO => bitwise::iszero,
        AND => bitwise::bitand,
        POP => stack::pop,
        MLOAD => memory::mload,
        MSTORE => memory::mstore,
        JUMP => control::jump,
        JUMPI => control::jumpi,
        JUMPDEST => control::jumpdest,
        PUSH0 => stack::push0,
        PUSH1 => stack::push::<1>,
        PUSH2 => stack::push::<2>,
        PUSH3 => stack::push::<3>,
        PUSH4 => stack::push::<4>,
        PUSH8 => stack::push::<8>,
        PUSH20 => stack::push::<20>,
        PUSH32 => stack::push::<32>,
        DUP1 => stack::dup::<1>,
        DUP2 => stack::dup::<2>,
        DUP3 => stack::dup::<3>,
        DUP4 => stack::dup::<4>,
        DUP5 => stack::dup::<5>,
        DUP6 => stack::dup::<6>,
        DUP7 => stack::dup::<7>,
        DUP8 => stack::dup::<8>,
        DUP9 => stack::dup::<9>,
        DUP10 => stack::dup::<10>,
        DUP11 => stack::dup::<11>,
        DUP12 => stack::dup::<12>,
        DUP13 => stack::dup::<13>,
        SWAP1 => stack::swap::<1>,
        SWAP2 => stack::swap::<2>,
        SWAP3 => stack::swap::<3>,
        SWAP4 => stack::swap::<4>,
        SWAP5 => stack::swap::<5>,
        SWAP6 => stack::swap::<6>,
        SWAP7 => stack::swap::<7>,
        SELFDESTRUCT => host::selfdestruct,
    );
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
    use super::*;

    fn compare_cached_path(
        code: &[u8],
        gas: u64,
        initial_stack: usize,
        spec: SpecId,
        observe_fallback: bool,
    ) -> InterpreterAction {
        let values: Vec<_> = (0..initial_stack).map(primitives::U256::from).collect();
        compare_cached_values_at(code, gas, &values, spec, observe_fallback, 0)
    }

    fn compare_cached_values_at(
        code: &[u8],
        gas: u64,
        values: &[primitives::U256],
        spec: SpecId,
        observe_fallback: bool,
        entry: usize,
    ) -> InterpreterAction {
        use crate::instructions::instruction_table;
        fn observer(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 95);
            context.interpreter.gas.set_remaining(80);
            ip
        }
        let mut table = instruction_table::<EthInterpreter, DummyHost>();
        if observe_fallback {
            // ADDRESS is outside the canonical inline set, so this exercises
            // synchronization around an overridden fallback while caching is on.
            table[bytecode::opcode::ADDRESS as usize] = crate::Instruction::new(observer);
        }
        let mut result = None;
        for reservoir in [0, 97] {
            let make = || {
                let mut interpreter = Interpreter::<EthInterpreter>::new(
                    SharedMemory::new(),
                    ExtBytecode::new(Bytecode::new_raw(Bytes::copy_from_slice(code))),
                    InputsImpl::default(),
                    false,
                    spec,
                    gas,
                );
                interpreter.gas = Gas::new_with_regular_gas_and_reservoir(gas, reservoir);
                for &value in values {
                    assert!(interpreter.stack.push(value));
                }
                interpreter.bytecode.absolute_jump(entry);
                interpreter
            };
            let mut cached = make();
            let mut plain = make();
            let actual = cached.run_plain(&table, &mut DummyHost::default());
            let plain_ip = plain.bytecode.ip();
            let expected = plain.run_plain_action::<DummyHost, false>(
                &table,
                &mut DummyHost::default(),
                plain_ip,
            );
            assert_eq!(actual, expected, "action and captured gas");
            assert_eq!(cached.gas, plain.gas, "all gas fields");
            assert_eq!(cached.stack, plain.stack, "stack contents and length");
            assert_eq!(cached.bytecode.pc(), plain.bytecode.pc());
            result = Some(actual);
        }
        result.unwrap()
    }

    #[test]
    fn signed_compare_xor_and_callvalue_kernels_match_plain() {
        use bytecode::opcode::*;
        use primitives::U256;
        let words = [
            U256::ZERO,
            U256::from(1),
            U256::MAX,
            U256::from_limbs([0, 0, 0, 1 << 63]),
            U256::from_limbs([u64::MAX, u64::MAX, u64::MAX, i64::MAX as u64]),
            U256::from_limbs([1, 0, 0, 1 << 63]),
            U256::from_limbs([0, 1, 0, 0]),
        ];
        for opcode in [SLT, SGT, XOR] {
            for a in words {
                for b in words {
                    for gas in 0..=4 {
                        compare_cached_values_at(
                            &[opcode, STOP],
                            gas,
                            &[a, b],
                            SpecId::OSAKA,
                            false,
                            0,
                        );
                    }
                }
            }
            for height in [0, 1] {
                let values = vec![U256::from(2); height];
                compare_cached_values_at(&[opcode, STOP], 100, &values, SpecId::OSAKA, false, 0);
            }
        }
        for height in [0, 1, 1023, 1024] {
            let values = vec![U256::from(2); height];
            for gas in 0..=3 {
                compare_cached_values_at(
                    &[CALLVALUE, STOP],
                    gas,
                    &values,
                    SpecId::OSAKA,
                    false,
                    0,
                );
            }
        }
    }

    #[test]
    fn destination_continuation_gas_stack_and_every_entry_match_plain() {
        use bytecode::opcode::*;
        use primitives::U256;
        for spec in [SpecId::FRONTIER, SpecId::OSAKA] {
            for target in [
                U256::ZERO,
                U256::from(1),
                U256::from(2),
                U256::MAX,
                U256::from_limbs([1, 1, 0, 0]),
            ] {
                for entry in 0..3 {
                    for gas in 0..=12 {
                        compare_cached_values_at(
                            &[JUMP, JUMPDEST, STOP],
                            gas,
                            &[target],
                            spec,
                            false,
                            entry,
                        );
                    }
                }
            }
        }
        for height in [0, 1, 2, 1023, 1024] {
            let values = vec![U256::from(1); height];
            for gas in [0, 7, 8, 9, 10, 100] {
                compare_cached_values_at(
                    &[JUMP, JUMPDEST, STOP],
                    gas,
                    &values,
                    SpecId::OSAKA,
                    false,
                    0,
                );
            }
        }
        // Each byte is attempted as a jump target; the two JUMPDEST bytes
        // inside PUSH2 data must remain invalid destinations.
        for target in 0..9u8 {
            let code = [
                PUSH1, target, JUMP, STOP, PUSH2, JUMPDEST, JUMPDEST, JUMPDEST, STOP,
            ];
            compare_cached_values_at(&code, 100, &[], SpecId::OSAKA, false, 0);
        }
        let code = [PUSH1, 3, JUMP, JUMPDEST, STOP];
        for entry in 0..code.len() {
            compare_cached_values_at(
                &code,
                100,
                &[U256::from(3), U256::from(3)],
                SpecId::OSAKA,
                false,
                entry,
            );
        }
    }

    #[test]
    fn destination_continuation_random_full_width_targets_match_plain() {
        use bytecode::opcode::*;
        use primitives::U256;
        let mut seed = 0xd671_2b35_a8c9_430fu64;
        for round in 0..2048 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let target = if round % 2 == 0 {
                U256::from(next() % 9)
            } else {
                U256::from_limbs([next(), next(), next(), next()])
            };
            let retained = U256::from_limbs([next(), next(), next(), next()]);
            let gas = match round % 4 {
                0 => next() % 24,
                1 => i64::MAX as u64,
                2 => (i64::MAX as u64) + 1,
                _ => u64::MAX,
            };
            compare_cached_values_at(
                &[JUMP, JUMPDEST, STOP, JUMPDEST, STOP, JUMPDEST, STOP],
                gas,
                &[retained, target],
                SpecId::OSAKA,
                false,
                0,
            );
        }
    }

    #[test]
    fn destination_continuation_respects_jumpdest_override() {
        use bytecode::opcode::*;
        fn overridden(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 92);
            assert_eq!(context.interpreter.stack.len(), 0);
            context.interpreter.gas.set_remaining(70);
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[JUMPDEST as usize] = crate::Instruction::new(overridden);
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                JUMP, JUMPDEST, STOP,
            ]))),
            InputsImpl::default(),
            false,
            SpecId::OSAKA,
            100,
        );
        assert!(interpreter.stack.push(primitives::U256::from(1)));
        let result = interpreter.run_plain(&table, &mut DummyHost::default());
        assert!(result.is_return());
        assert_eq!(interpreter.gas.remaining(), 70);
        assert_eq!(interpreter.stack.len(), 0);
    }

    #[test]
    fn conditional_destination_gas_stack_and_every_entry_match_plain() {
        use bytecode::opcode::*;
        use primitives::U256;
        for spec in [SpecId::FRONTIER, SpecId::OSAKA] {
            for target in [
                U256::ZERO,
                U256::from(1),
                U256::from(2),
                U256::from(3),
                U256::MAX,
                U256::from_limbs([2, 1, 0, 0]),
            ] {
                for condition in [
                    U256::ZERO,
                    U256::from(1),
                    U256::MAX,
                    U256::from_limbs([0, 0, 0, 1]),
                ] {
                    for entry in 0..5 {
                        for gas in 0..=15 {
                            compare_cached_values_at(
                                &[JUMPI, STOP, JUMPDEST, GAS, STOP],
                                gas,
                                &[condition, target],
                                spec,
                                false,
                                entry,
                            );
                        }
                    }
                    // A taken target equal to fallthrough deliberately uses
                    // normal JUMPDEST dispatch; its behavior is still exact.
                    compare_cached_values_at(
                        &[JUMPI, JUMPDEST, STOP],
                        100,
                        &[condition, target],
                        spec,
                        false,
                        0,
                    );
                }
            }
        }
        for height in [0, 1, 2, 1023, 1024] {
            let values = vec![U256::from(2); height];
            for gas in [0, 9, 10, 11, 12, 100] {
                compare_cached_values_at(
                    &[JUMPI, STOP, JUMPDEST, STOP],
                    gas,
                    &values,
                    SpecId::OSAKA,
                    false,
                    0,
                );
            }
        }
        for target in 0..9u8 {
            let code = [
                PUSH1, target, JUMPI, STOP, PUSH2, JUMPDEST, JUMPDEST, JUMPDEST, STOP,
            ];
            for condition in [U256::ZERO, U256::from(1)] {
                for entry in 0..code.len() {
                    compare_cached_values_at(
                        &code,
                        100,
                        &[condition, condition],
                        SpecId::OSAKA,
                        false,
                        entry,
                    );
                }
            }
        }
    }

    #[test]
    fn conditional_destination_random_full_width_operands_match_plain() {
        use bytecode::opcode::*;
        use primitives::U256;
        let mut seed = 0xd671_2b35_a8c9_430fu64;
        for round in 0..2048 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let target = if round % 2 == 0 {
                U256::from(next() % 9)
            } else {
                U256::from_limbs([next(), next(), next(), next()])
            };
            let condition = if round % 3 == 0 {
                U256::ZERO
            } else {
                U256::from_limbs([next(), next(), next(), next()])
            };
            let retained = U256::from_limbs([next(), next(), next(), next()]);
            let gas = match round % 4 {
                0 => next() % 24,
                1 => i64::MAX as u64,
                2 => (i64::MAX as u64) + 1,
                _ => u64::MAX,
            };
            compare_cached_values_at(
                &[JUMPI, JUMPDEST, STOP, JUMPDEST, STOP, JUMPDEST, STOP],
                gas,
                &[retained, condition, target],
                SpecId::OSAKA,
                false,
                0,
            );
        }
    }

    #[test]
    fn conditional_destination_respects_jumpdest_override() {
        use bytecode::opcode::*;
        fn overridden(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 90);
            assert_eq!(context.interpreter.stack.len(), 0);
            context.interpreter.gas.set_remaining(70);
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[JUMPDEST as usize] = crate::Instruction::new(overridden);
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                JUMPI, STOP, JUMPDEST, STOP,
            ]))),
            InputsImpl::default(),
            false,
            SpecId::OSAKA,
            100,
        );
        assert!(interpreter.stack.push(primitives::U256::from(1)));
        assert!(interpreter.stack.push(primitives::U256::from(2)));
        let result = interpreter.run_plain(&table, &mut DummyHost::default());
        assert!(result.is_return());
        assert_eq!(interpreter.gas.remaining(), 70);
        assert_eq!(interpreter.stack.len(), 0);
    }

    #[test]
    fn conditional_destination_respects_jumpi_override() {
        use bytecode::opcode::*;
        fn overridden(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 100);
            assert_eq!(context.interpreter.stack.len(), 2);
            context.interpreter.gas.set_remaining(70);
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[JUMPI as usize] = crate::Instruction::new(overridden);
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                JUMPI, STOP, JUMPDEST, STOP,
            ]))),
            InputsImpl::default(),
            false,
            SpecId::OSAKA,
            100,
        );
        assert!(interpreter.stack.push(primitives::U256::from(1)));
        assert!(interpreter.stack.push(primitives::U256::from(2)));
        let result = interpreter.run_plain(&table, &mut DummyHost::default());
        assert!(result.is_return());
        assert_eq!(interpreter.gas.remaining(), 70);
        assert_eq!(interpreter.stack.len(), 2);
    }

    #[test]
    fn cached_stack_fallback_observes_and_replaces_stack() {
        use bytecode::opcode::*;
        use primitives::U256;
        fn observe(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(
                context.interpreter.stack.data(),
                &[U256::from(7), U256::from(8)]
            );
            context.interpreter.stack = Stack::new();
            assert!(context.interpreter.stack.push(U256::from(9)));
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[ADDRESS as usize] = crate::Instruction::new(observe);
        let make = || {
            Interpreter::<EthInterpreter>::new(
                SharedMemory::new(),
                ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                    PUSH1, 7, PUSH1, 8, ADDRESS, DUP1, ADD, STOP,
                ]))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                100,
            )
        };
        let mut cached = make();
        let mut plain = make();
        let actual = cached.run_plain(&table, &mut DummyHost::default());
        let ip = plain.bytecode.ip();
        let expected = plain.run_plain_action::<_, false>(&table, &mut DummyHost::default(), ip);
        assert_eq!(actual, expected);
        assert_eq!(cached.gas, plain.gas);
        assert_eq!(cached.stack, plain.stack);
        assert_eq!(cached.stack.data(), &[U256::from(18)]);
    }

    #[test]
    fn cached_stack_exact_fault_boundaries_match_unsigned_path() {
        use bytecode::opcode::*;
        for code in [
            &[PUSH1, 7, CALL][..],
            &[PUSH1, 7, CREATE][..],
            &[PUSH0, PUSH0, RETURN][..],
            &[PUSH0, PUSH0, REVERT][..],
        ] {
            compare_cached_path(code, 100, 0, SpecId::OSAKA, false);
        }
        for height in [0, 1, 2, 1022, 1023, 1024] {
            for gas in [0, 1, 2, 3, 5, 6, 8, 9, 100] {
                for code in [
                    &[PUSH1, 1, DUP1, SWAP1, POP, ADD, STOP][..],
                    &[POP, CALLDATASIZE, DUP1, ADD, STOP][..],
                    &[PUSH1, 0, JUMPI, STOP][..],
                ] {
                    compare_cached_path(code, gas, height, SpecId::OSAKA, false);
                }
            }
        }
    }

    #[test]
    fn cached_environment_values_match_unsigned_path() {
        use bytecode::opcode::*;
        use primitives::{Address, U256};
        let table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        for len in [0, 1, 31, 32, 33, 63, 64, 65] {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            for offset in [
                U256::ZERO,
                U256::from(1),
                U256::from(31),
                U256::from(32),
                U256::from(64),
                U256::MAX,
            ] {
                let make = || {
                    let mut i = Interpreter::<EthInterpreter>::new(
                        SharedMemory::new(),
                        ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                            CALLDATALOAD,
                            CALLDATASIZE,
                            CALLER,
                            RETURNDATASIZE,
                            GAS,
                            STOP,
                        ]))),
                        InputsImpl {
                            caller_address: Address::from([0x53; 20]),
                            input: crate::CallInput::Bytes(Bytes::copy_from_slice(&bytes)),
                            ..InputsImpl::default()
                        },
                        false,
                        SpecId::OSAKA,
                        100,
                    );
                    i.return_data.set_buffer(Bytes::from_static(&[4, 3, 2, 1]));
                    assert!(i.stack.push(offset));
                    i
                };
                let mut cached = make();
                let mut plain = make();
                let actual = cached.run_plain(&table, &mut DummyHost::default());
                let ip = plain.bytecode.ip();
                let expected =
                    plain.run_plain_action::<_, false>(&table, &mut DummyHost::default(), ip);
                assert_eq!(actual, expected);
                assert_eq!(cached.gas, plain.gas);
                assert_eq!(cached.stack, plain.stack);
                assert_eq!(cached.bytecode.pc(), plain.bytecode.pc());
                let mut word = [0u8; 32];
                if offset < U256::from(len) {
                    let start = offset.to::<usize>();
                    let n = (len - start).min(32);
                    word[..n].copy_from_slice(&bytes[start..start + n]);
                }
                assert_eq!(cached.stack.data()[0], U256::from_be_bytes(word));
                assert_eq!(cached.stack.data()[1], U256::from(len));
                assert_eq!(cached.stack.data()[2], U256::from_be_slice(&[0x53; 20]));
                assert_eq!(cached.stack.data()[3], U256::from(4));
                assert_eq!(cached.stack.data()[4], U256::from(89));
            }
        }
    }

    #[test]
    fn cached_environment_faults_match_unsigned_path() {
        use bytecode::opcode::*;
        for opcode in [CALLER, CALLDATASIZE, RETURNDATASIZE, GAS] {
            for gas in [0, 1, 2, 3, 4, 5, 100, i64::MAX as u64, u64::MAX] {
                for height in [0, 1023, 1024] {
                    for spec in [SpecId::FRONTIER, SpecId::BYZANTIUM, SpecId::OSAKA] {
                        compare_cached_path(&[opcode, STOP], gas, height, spec, false);
                        compare_cached_path(&[PUSH0, POP, opcode, STOP], gas, height, spec, false);
                    }
                }
            }
        }
        for gas in 0..15 {
            for height in [0, 1, 1023, 1024] {
                compare_cached_path(
                    &[CALLDATALOAD, GAS, STOP],
                    gas,
                    height,
                    SpecId::OSAKA,
                    false,
                );
            }
        }
        compare_cached_path(
            &[GAS, GAS, ADD, CALLDATASIZE, CALLER, RETURNDATASIZE, STOP],
            100,
            0,
            SpecId::OSAKA,
            false,
        );
    }

    #[test]
    fn cached_memory_boundaries_match_unsigned_path() {
        use bytecode::opcode::*;
        use primitives::U256;
        let table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        for opcode in [MLOAD, MSTORE] {
            for gas in [0, 2, 3, 5, 6, 9, 100, i64::MAX as u64, u64::MAX] {
                for offset in [
                    U256::ZERO,
                    U256::from(1),
                    U256::from(31),
                    U256::from(32),
                    U256::from(64),
                    U256::from(usize::MAX),
                    U256::MAX,
                ] {
                    for initial_words in [0, 4] {
                        for limit in [0, 31, 32, 64, u64::MAX] {
                            // A practically unbounded gas budget can authorize an
                            // impossible native allocation; exercise saturation at
                            // bounded budgets and full-width gas at small offsets.
                            // Without the `memory_limit` feature no limit
                            // rejects that offset before the allocation.
                            let unbounded = limit == u64::MAX || !cfg!(feature = "memory_limit");
                            if offset == U256::from(usize::MAX) && gas > 100 && unbounded {
                                continue;
                            }
                            let make = || {
                                let mut i = Interpreter::<EthInterpreter>::new(
                                    SharedMemory::new(),
                                    ExtBytecode::new(Bytecode::new_raw(Bytes::from(vec![
                                        opcode, GAS, STOP,
                                    ]))),
                                    InputsImpl::default(),
                                    false,
                                    SpecId::OSAKA,
                                    u64::MAX,
                                );
                                if initial_words != 0 {
                                    assert!(i.resize_memory(
                                        DummyHost::default().gas_params(),
                                        0,
                                        initial_words * 32
                                    ));
                                    // Isolate execution budgets while retaining the charged memory state.
                                }
                                i.gas.set_remaining(gas);
                                i.memory.set_memory_limit(limit);
                                if opcode == MSTORE {
                                    assert!(i.stack.push(U256::MAX));
                                }
                                assert!(i.stack.push(offset));
                                i
                            };
                            let mut cached = make();
                            let mut plain = make();
                            let actual = cached.run_plain(&table, &mut DummyHost::default());
                            let ip = plain.bytecode.ip();
                            let expected = plain.run_plain_action::<DummyHost, false>(
                                &table,
                                &mut DummyHost::default(),
                                ip,
                            );
                            assert_eq!(actual, expected);
                            assert_eq!(cached.gas, plain.gas);
                            assert_eq!(cached.stack, plain.stack);
                            assert_eq!(
                                &*cached.memory.context_memory(),
                                &*plain.memory.context_memory()
                            );
                            assert_eq!(cached.bytecode.pc(), plain.bytecode.pc());
                        }
                    }
                }
            }
        }
        for height in [0, 1, 2, 1024] {
            for gas in [0, 2, 3, 6, 100] {
                for code in [&[MLOAD, STOP][..], &[MSTORE, STOP][..]] {
                    compare_cached_path(code, gas, height, SpecId::OSAKA, false);
                }
            }
        }
    }

    #[test]
    fn cached_gas_fault_boundaries_match_uncached() {
        use bytecode::opcode::*;
        for (code, gas, stack, result) in [
            (
                vec![PUSH1, 1, PUSH1, 2, ADD, STOP],
                8,
                0,
                InstructionResult::OutOfGas,
            ),
            (
                vec![PUSH1, 1, POP, ADD, STOP],
                20,
                0,
                InstructionResult::StackUnderflow,
            ),
            (
                vec![PUSH1, 7, DUP1, STOP],
                20,
                1023,
                InstructionResult::StackOverflow,
            ),
            (
                vec![PUSH1, 7, DUP1, STOP],
                5,
                1023,
                InstructionResult::OutOfGas,
            ),
            (
                vec![PUSH1, 7, POP, DUP1, STOP],
                20,
                0,
                InstructionResult::StackOverflow,
            ),
        ] {
            let action = compare_cached_path(&code, gas, stack, SpecId::OSAKA, false);
            assert_eq!(action.instruction_result(), Some(result));
        }
    }

    #[test]
    fn cached_gas_activation_priority_matches_uncached() {
        use bytecode::opcode::*;
        for (gas, result) in [
            (20, InstructionResult::NotActivated),
            (7, InstructionResult::OutOfGas),
        ] {
            let action = compare_cached_path(
                &[PUSH1, 0, POP, SHL, STOP],
                gas,
                0,
                SpecId::BYZANTIUM,
                false,
            );
            assert_eq!(action.instruction_result(), Some(result));
        }
    }

    #[test]
    fn cached_gas_fallback_observes_and_reloads_budget() {
        use bytecode::opcode::*;
        let action = compare_cached_path(
            &[PUSH1, 1, POP, ADDRESS, PUSH1, 2, STOP],
            100,
            0,
            SpecId::OSAKA,
            true,
        );
        assert_eq!(action.instruction_result(), Some(InstructionResult::Stop));
        match action {
            InterpreterAction::Return(result) => assert_eq!(result.gas.remaining(), 77),
            _ => panic!("expected return"),
        }
    }

    #[test]
    fn cached_gas_full_width_entry_matches_uncached() {
        use bytecode::opcode::*;
        for gas in [i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX - 97] {
            compare_cached_path(
                &[PUSH1, 1, PUSH1, 2, ADD, GAS, POP, STOP],
                gas,
                0,
                SpecId::OSAKA,
                false,
            );
        }
    }

    #[test]
    fn cached_gas_large_fallback_continues_at_next_instruction() {
        use bytecode::opcode::*;
        fn raise_budget(ip: Ip, context: InstructionContext<'_, DummyHost, EthInterpreter>) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 95);
            context.interpreter.gas.set_remaining(u64::MAX);
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[ADDRESS as usize] = crate::Instruction::new(raise_budget);
        let make = || {
            Interpreter::<EthInterpreter>::new(
                SharedMemory::new(),
                ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                    PUSH1, 1, POP, ADDRESS, PUSH1, 2, PUSH1, 3, ADD, STOP,
                ]))),
                InputsImpl::default(),
                false,
                SpecId::OSAKA,
                100,
            )
        };
        let mut cached = make();
        let mut plain = make();
        let actual = cached.run_plain(&table, &mut DummyHost::default());
        let plain_ip = plain.bytecode.ip();
        let expected =
            plain.run_plain_action::<DummyHost, false>(&table, &mut DummyHost::default(), plain_ip);
        assert_eq!(actual, expected);
        assert_eq!(cached.gas, plain.gas);
        assert_eq!(cached.stack, plain.stack);
        assert_eq!(cached.bytecode.pc(), plain.bytecode.pc());
        assert_eq!(cached.gas.remaining(), u64::MAX - 9);
        assert_eq!(cached.stack.len(), 1);
    }

    #[test]
    fn cached_jump_boundaries_match_uncached() {
        use bytecode::opcode::*;
        for (code, gas, result) in [
            (
                vec![PUSH1, 3, JUMP, JUMPDEST, STOP],
                100,
                InstructionResult::Stop,
            ),
            (
                vec![PUSH1, 0, JUMP, STOP],
                100,
                InstructionResult::InvalidJump,
            ),
            (
                vec![PUSH1, 3, JUMP, JUMPDEST, STOP],
                10,
                InstructionResult::OutOfGas,
            ),
            (
                vec![PUSH1, 0, POP, JUMP, STOP],
                100,
                InstructionResult::StackUnderflow,
            ),
            (
                vec![PUSH1, 1, JUMPI, STOP],
                100,
                InstructionResult::StackUnderflow,
            ),
            (
                vec![PUSH1, 0, PUSH1, 255, JUMPI, STOP],
                100,
                InstructionResult::Stop,
            ),
            (
                vec![PUSH1, 1, PUSH1, 5, JUMPI, JUMPDEST, STOP],
                100,
                InstructionResult::Stop,
            ),
            (
                vec![PUSH1, 1, PUSH1, 0, JUMPI, STOP],
                100,
                InstructionResult::InvalidJump,
            ),
            (
                vec![PUSH1, 0, PUSH1, 255, JUMPI, STOP],
                15,
                InstructionResult::OutOfGas,
            ),
        ] {
            let action = compare_cached_path(&code, gas, 0, SpecId::OSAKA, false);
            assert_eq!(action.instruction_result(), Some(result));
        }
    }

    #[test]
    fn cached_push2_jump_step_matches_uncached_at_every_boundary() {
        use bytecode::opcode::*;
        use primitives::U256;
        let codes: [&[u8]; 9] = [
            // Unconditional: accepted target, a target that is not a JUMPDEST, one past the end.
            &[PUSH2, 0, 6, JUMP, STOP, STOP, JUMPDEST, STOP],
            &[PUSH2, 0, 5, JUMP, STOP, STOP, JUMPDEST, STOP],
            &[PUSH2, 1, 6, JUMP, STOP, STOP, JUMPDEST, STOP],
            // Conditional, the condition taken from the initial stack.
            &[PUSH2, 0, 6, JUMPI, STOP, STOP, JUMPDEST, STOP],
            &[PUSH2, 0, 5, JUMPI, STOP, STOP, JUMPDEST, STOP],
            &[PUSH2, 1, 6, JUMPI, STOP, STOP, JUMPDEST, STOP],
            // The destination is the instruction after the JUMPI.
            &[PUSH2, 0, 4, JUMPI, JUMPDEST, STOP],
            // Another successor, and a PUSH2 cut short by the end of the code.
            &[PUSH2, 0, 6, ADD, STOP, STOP, JUMPDEST, STOP],
            &[PUSH2, 0, 6],
        ];
        let one = U256::from(1u64);
        let high_limb_only = U256::from_limbs([0, 0, 0, 1]);
        let mut stacks: Vec<Vec<U256>> = vec![
            vec![],
            vec![U256::ZERO],
            vec![one],
            vec![high_limb_only],
            vec![U256::MAX],
        ];
        for (height, top) in [(1023, U256::ZERO), (1023, one), (1024, one)] {
            let mut values = vec![one; height];
            values[height - 1] = top;
            stacks.push(values);
        }
        for code in codes {
            for values in &stacks {
                for gas in (0..=16u64).chain([100]) {
                    compare_cached_values_at(code, gas, values, SpecId::OSAKA, false, 0);
                }
            }
        }
        // Exact gas of the fused steps: 3 + 8 + 1 and 3 + 10 (+ 1 when taken).
        for (code, values, gas, result) in [
            (codes[0], vec![], 12, InstructionResult::Stop),
            (codes[0], vec![], 11, InstructionResult::OutOfGas),
            (codes[1], vec![], 100, InstructionResult::InvalidJump),
            (codes[3], vec![one], 14, InstructionResult::Stop),
            (codes[3], vec![one], 13, InstructionResult::OutOfGas),
            (codes[3], vec![U256::ZERO], 13, InstructionResult::Stop),
            (codes[3], vec![U256::ZERO], 12, InstructionResult::OutOfGas),
            (codes[3], vec![high_limb_only], 14, InstructionResult::Stop),
            (codes[3], vec![], 100, InstructionResult::StackUnderflow),
            (codes[4], vec![one], 100, InstructionResult::InvalidJump),
            (codes[4], vec![U256::ZERO], 100, InstructionResult::Stop),
        ] {
            let action = compare_cached_values_at(code, gas, &values, SpecId::OSAKA, false, 0);
            assert_eq!(action.instruction_result(), Some(result));
        }
    }

    #[test]
    fn cached_gas_return_boundary_matches_uncached() {
        use bytecode::opcode::*;
        let action =
            compare_cached_path(&[PUSH1, 0, PUSH1, 0, RETURN], 100, 0, SpecId::OSAKA, false);
        assert_eq!(action.instruction_result(), Some(InstructionResult::Return));
    }

    #[test]
    fn cached_gas_respects_canonical_table_override() {
        use bytecode::opcode::*;
        fn overridden_add(
            ip: Ip,
            context: InstructionContext<'_, DummyHost, EthInterpreter>,
        ) -> Ip {
            assert_eq!(context.interpreter.gas.remaining(), 94);
            context.interpreter.gas.set_remaining(50);
            ip
        }
        let mut table = crate::instructions::instruction_table::<EthInterpreter, DummyHost>();
        table[ADD as usize] = crate::Instruction::new(overridden_add);
        let mut interpreter = Interpreter::<EthInterpreter>::new(
            SharedMemory::new(),
            ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                PUSH1, 1, PUSH1, 2, ADD, STOP,
            ]))),
            InputsImpl::default(),
            false,
            SpecId::OSAKA,
            100,
        );
        let action = interpreter.run_plain(&table, &mut DummyHost::default());
        assert_eq!(action.instruction_result(), Some(InstructionResult::Stop));
        assert_eq!(interpreter.gas.remaining(), 50);
        assert_eq!(interpreter.stack.len(), 2);
    }

    #[test]
    fn cached_gas_mixed_sequences_match_uncached() {
        use bytecode::opcode::*;
        let binary = [ADD, SUB, MUL, DIV, LT, GT, EQ, AND, OR, SHL, SHR];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..64 {
            let mut code = Vec::new();
            for _ in 0..16 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                code.extend_from_slice(&[PUSH1, seed as u8, PUSH1, (seed >> 8) as u8]);
                code.push(binary[(seed as usize >> 16) % binary.len()]);
                code.extend_from_slice(&[DUP1, SWAP1, POP, NOT, ISZERO, POP, GAS, POP, JUMPDEST]);
            }
            code.push(STOP);
            let action = compare_cached_path(&code, 100_000, 0, SpecId::OSAKA, false);
            assert_eq!(action.instruction_result(), Some(InstructionResult::Stop));
        }
    }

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
